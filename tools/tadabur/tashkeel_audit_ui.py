"""Blind web UI for the owner's listening session (#87 for #61; first built for #60).

Serves the session worklist (:mod:`tadabur.listening_session`) so the owner can listen to
each site and record **what the reciter said**, one shuffled queue across three questions:

* **tashkeel** — which mark is on the highlighted letter: fatha, damma, kasra, sukun or
  unclear. Prescribed-haraka and prescribed-sukun sites ask the same question and look the
  same on the page;
* **shaddah** — was the highlighted consonant held (doubled), not held, or unclear;
* **consonant** — which of the pair's two letters was said, or unclear. The P3.5 nominal
  rejects come up here and in shaddah, indistinguishable from the mined sites;
* **word** — was the highlighted word recited correctly: yes, no or unclear. Ship A's random
  word sample (:mod:`tadabur.word_sample`, #126) asks it, given with ``--words``; so does the
  catch-loss audit (:mod:`tadabur.catch_loss_audit`, #225 round 2,
  #257 round 3), given with
  ``--catch-loss`` and its look clip cache with ``--clip-cache``. The word is shown whole,
  since judging it needs its text; it may be a word another row asks about (in another
  recitation), so word rows are asked **after** every other row (:func:`queue`), once those
  answers are given.

The synthetic-edit check (#107, :mod:`tadabur.edit_check`) shares the queue: each of its
items asks the shaddah or consonant question of its mark and whether the recitation
sounds natural (:data:`~tadabur.listening_session.NATURALNESS`); the page saves
both together as one verdict. An edit and its decoy are indistinguishable on the page: the
UI loads only the truth-site skeletons (the source's reference and carrier, an opaque id
and file name), never the edit manifest, and plays the item whole. The planted dropped-vowel
check (#343) also shows each item's Uthmani words with every mark stripped, the truth panel's
own text (:func:`tadabur.edit_check.edit_text`), never the masked reference: it asks the same
mark question there, so its text must stay blind too.

**The page is blind** (ADR-0007). It never receives a model's output, the mark or letter
the mushaf prescribes, the site's stratum, source, id or sampling weight, or any running
tally: :meth:`SessionState.payload` builds the only thing it is sent. The displayed text
hides the answer of **every** session site wherever its word appears, not only the site on
screen, because the page receives the whole queue at once: two sites in one segment (or in
the same word of the same ayah recited by another reciter) would otherwise show each
other's answer. A word is its ayah and Uthmani word index, whatever its realization: a
segment ending in waqf realizes its last word differently from a whole-ayah reference in
wasl, so the carrier is placed in each realization where the two match unchanged, and a
word where it cannot be placed is hidden whole. Per question, the answer and the phonetic cues that would give it away are
hidden: for tashkeel the haraka with any madd or qalqala after the carrier; for shaddah the
doubled consonant (shown once) and the haraka after it; for consonant the letter (shown as
``◌``, a geminate once) and a qalqala mark after it, which only some letters take. Sites
are addressed by an opaque key, so not even the id says where a site came from. Progress
is only "n of N answered".

Each answer is written straight into the tracked verdicts file
(``listening_session/verdicts.jsonl``) keyed by site id, so the UI resumes from it and
committing it is the only step after the session. Sites can be queued for another listen,
each with a note the page shows (``listening_session/review.jsonl``, ``--review``): the
listener steps through them, and saving a queued site's answer takes it off the list. The queue is every site and item in one
seeded order of their ids (:func:`~tadabur.listening_session.shuffled`). Audio is the
site's **excerpt** (the carrier's word and one either side) sliced from the staged clip, or
the whole segment on request; every clip is checked against the staged-clip registry's
checksum and length, and every edit-check item against its checksum, before the server
starts.

Usage (from ``tools/``; ``python -m tadabur.listening_session fetch`` copies the audio)::

  python -m tadabur.tashkeel_audit_ui --audio-dir <session audio> --host 0.0.0.0 [--port 8000] \
      [--worklist tadabur/ship_a/worklist.jsonl --words tadabur/ship_a/word_sample.jsonl]

or the catch-loss audit's worklist alone from the box's look clip cache (its launcher,
``scripts/issue-225-audit.sh``, was deleted with its tests after the sitting finished; recover it
with ``git show 6866896c:scripts/issue-225-audit.sh``), playing each item's snip when its
sidecar is given and the whole look clip on the "Whole" control (``whole=1``) either way::

  python -m tadabur.tashkeel_audit_ui --catch-loss <catch_loss/worklist.jsonl> \
      --clip-cache /root/scratch/tlog/r2/clips --verdicts <catch_loss/verdicts.jsonl> \
      --snips <catch_loss/snips.jsonl> --host 0.0.0.0

``--snips`` is the sidecar ``python -m tadabur.word_snips build`` writes beside the worklist
from the committed word times; without it an item plays its whole clip, exactly as before.
With it a verdict records whether the whole clip played (:func:`SessionState.audio`).

The owner truth panel (#339) is the third single-worklist mode: its draw's blind worklist is
served from the same look clip cache, each item playing its whole clip, and a site asks which
mark was heard while a word item asks the word question. The page shows each item's words as
Uthmani text with every tashkeel stripped (:func:`tadabur.truth_panel_worklist.panel_text`);
the row's phoneme reference never reaches it. The page is told nothing else the draw knows, and
each answer is saved under the item's id::

  python -m tadabur.tashkeel_audit_ui --panel tadabur/truth_panel/worklist.jsonl \\
      --clip-cache /root/scratch/tlog/fresh-clips --host 0.0.0.0

``tadabur/truth_panel/README.md`` carries the cuda-dev sitting and the draw's launch.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import io
import json
import threading
import wave
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .audio import (
    TARGET_SAMPLE_RATE,
    decode_to_mono_16k_with_rate_and_decoder,
    read_audio,
    read_audio_bytes,
)
from .audit_http import AuditHandler, serve
from .catch_loss_worklist import (
    CatchLossRow,
    read_catch_loss_worklist,
    verify_clip_digests,
    verify_clips,
)
from .edit_check import (
    BLIND_CHECK_PATH,
    PLANTED_BLIND_CHECK,
    WORDS_PATH,
    EditCheckSite,
    check_page_order,
    edit_text,
)
from .edit_check import load_edit_check
from .edit_check import verify_audio as verify_edit_check_audio
from .listening_session import (
    MADD,
    NATURALNESS,
    SALT,
    SHADDAH_MODE,
    TASHKEEL_MODE,
    REVIEW_PATH,
    VERDICTS_PATH,
    WORKLIST_PATH,
    SessionSite,
    Verdict,
    load_worklist,
    read_review,
    read_verdicts,
    run_start,
    shuffled,
    write_review,
    write_verdicts,
)
from .staged_audio import StagedClip, load_staged_clips, verify_staged
from .sukun_reference import QALQALA
from .truth_sites import CONSONANTS, HARAKA_CHARS, HELD, NOT_HELD, SUKUN, UNCLEAR
from .truth_panel_worklist import PanelRow, PanelText, panel_text, read_panel_worklist
from .word_sample import WORD_MODE, WORD_VERDICTS, WordSite, load_words
from .word_snips import ALIGNMENT, WHOLE_CLIP, Snip, read_snips

_PAGE_PATH = Path(__file__).parent / "tashkeel_audit_page.html"
#: The page's logic, a module with no DOM in it, so it is tested on its own.
_SCRIPT_PATH = Path(__file__).parent / "tashkeel_audit_session.mjs"

#: What the page shows in place of the letter under test in consonant mode.
HIDDEN_LETTER = "◌"
#: The note a site the listener queues for another listen is shown with.
LISTENER_REVIEW_NOTE = "You marked this site to review."
_HARAKAT = frozenset(HARAKA_CHARS.values())
#: Characters after a tashkeel carrier that would give its mark away.
_MARK_TELLS = _HARAKAT | MADD | {QALQALA}
#: Every letter a reference can show, not only the 28 core consonants: a panel's word keeps
#: the madd alef and the ghunna spellings when its marks are blanked.
_LETTERS = CONSONANTS | frozenset("اٲں۾")

#: The answers offered per mode, in a fixed order that never depends on the site.
_TASHKEEL_CHOICES = (*HARAKA_CHARS, SUKUN, UNCLEAR)  # fatha, damma, kasra
_SHADDAH_CHOICES = (HELD, NOT_HELD, UNCLEAR)

#: A row of the queue: a session site, a synthetic-edit check item (which also asks
#: whether it sounds natural), a sampled word, a catch-loss audit word, or an owner
#: truth-panel item (both asked whether the word was recited correctly).
Row = SessionSite | EditCheckSite | WordSite | CatchLossRow | PanelRow


def judges_word(row: Row) -> bool:
    """Whether the row asks about a whole word: the word samples, the catch-loss audit and the
    owner truth panel's word items."""
    return row.mode == WORD_MODE


def choices(row: Row) -> tuple[str, ...]:
    """The answers the page offers for ``row``: the same for every site of its mode, so
    the order cannot hint at the prescribed one (a pair's letters in label order)."""
    if judges_word(row):
        return WORD_VERDICTS
    if row.mode == TASHKEEL_MODE:
        return _TASHKEEL_CHOICES
    if row.mode == SHADDAH_MODE:
        return _SHADDAH_CHOICES
    return (*row.site.mark.split("↔"), UNCLEAR)


#: A word every row reciting it shares: the ayah and the Uthmani word index.
Word = tuple[str, int]


@dataclass(frozen=True)
class Target:
    """Where one site's answer sits: its word, the word as that site's row realizes it
    (waqf, wasl and a segment's start realize one word differently), the carrier's offset
    in that realization, and the question asked there."""

    word: Word
    text: str
    offset: int
    mode: str


def _words(row: Row) -> list[tuple[Word, str, int]]:
    """Each word of the row's reference as ``(word, its realized text, its start)``."""
    reference, offsets = row.site.reference, row.word_offsets
    return [
        ((row.site.surah_ayah, row.word_start + k), reference[start:end], start)
        for k, (start, end) in enumerate(zip(offsets, offsets[1:]))
    ]


def target_of(row: Row) -> Target:
    index = row.site.reference_index
    word, text, start = [w for w in _words(row) if w[2] <= index][-1]
    return Target(word, text, index - start, row.mode)


def _answer_end(text: str, offset: int) -> int:
    """The end of what can give away an answer at ``offset``: the carrier's run of equal
    letters, then everything up to the next consonant."""
    end = offset + 1
    while end < len(text) and text[end] == text[offset]:
        end += 1
    while end < len(text) and text[end] not in CONSONANTS:
        end += 1
    return end


def mapped_offset(target: Target, text: str) -> int | None:
    """Where ``target``'s carrier sits in ``text``, another realization of its word: the
    same offset when the realizations agree, else the offset its answer span maps to where
    the two strings match unchanged (difflib's matching blocks). ``None`` when the span
    does not survive whole in one block, so the carrier cannot be placed with certainty."""
    if text == target.text:
        return target.offset
    end = _answer_end(target.text, target.offset)
    matcher = difflib.SequenceMatcher(None, target.text, text, autojunk=False)
    for a, b, size in matcher.get_matching_blocks():
        if a <= target.offset and end <= a + size:
            return b + target.offset - a
    return None


def _hide(reference: str, shown: list[str], index: int, mode: str) -> None:
    """Blank (or replace) in ``shown`` what would give away ``mode``'s answer at ``index``."""
    def blank_while(start: int, chars) -> int:
        while start < len(reference) and reference[start] in chars:
            shown[start] = ""
            start += 1
        return start

    if mode == TASHKEEL_MODE:
        blank_while(index + 1, _MARK_TELLS)
        return
    after_run = blank_while(index + 1, {reference[index]})
    if mode == SHADDAH_MODE:
        blank_while(after_run, _HARAKAT)
    else:
        shown[index] = HIDDEN_LETTER
        blank_while(after_run, {QALQALA})


def _hide_word(text: str, shown: list[str], start: int) -> None:
    """Hide a whole word: every letter shown as :data:`HIDDEN_LETTER`, every mark blanked."""
    for k, char in enumerate(text):
        if char in _LETTERS:
            shown[start + k] = HIDDEN_LETTER
        elif not char.isspace():
            shown[start + k] = ""


def masked(row: Row, targets: Mapping[Word, list[Target]]) -> list[str]:
    """The row's reference as the page shows it, character by character, with the answer of
    every target in any of its words hidden, whichever realization of the word the target
    was found in (:func:`mapped_offset`). A target that cannot be placed in this row's
    realization hides the whole word."""
    reference = row.site.reference
    shown = list(reference)
    for word, text, start in _words(row):
        for target in targets.get(word, ()):
            offset = mapped_offset(target, text)
            if offset is None:
                _hide_word(text, shown, start)
            else:
                _hide(reference, shown, start + offset, target.mode)
    return shown


def blind_reference(
    row: Row, targets: Mapping[Word, list[Target]]
) -> tuple[str, str, str]:
    """:func:`masked` split around the row's carrier. The highlight runs from the first
    letter of the carrier's geminate (the carrier itself if it is single) to the carrier,
    then over what is read with it: the blanked answer and any harakat left after it. It
    stops at the next letter, even one equal to the carrier. A sampled word's highlight is
    the whole word. A panel item is not masked: :func:`panel_reference` shows its text."""
    reference, shown = row.site.reference, masked(row, targets)
    if judges_word(row):
        anchor, end = row.word_span
        return "".join(shown[:anchor]), reference[anchor:end], "".join(shown[end:])
    anchor = run_start(reference, row.site.reference_index)
    end = row.site.reference_index + 1
    while end < len(reference) and (not shown[end] or reference[end] in _HARAKAT):
        end += 1
    return "".join(shown[:anchor]), "".join(shown[anchor:end]), "".join(shown[end:])


def panel_reference(row: PanelRow | EditCheckSite, text: PanelText) -> tuple[str, str, str]:
    """A panel item's words split around its highlight: a site's carrier letter, or a word
    item's whole word. Every character shown is a base letter, so no mark is on the page."""
    words = text.words
    if len(words) != len(row.word_offsets) - 1:
        raise ValueError(f"{row.site.site_id}: its text has {len(words)} words, not "
                         f"{len(row.word_offsets) - 1}")
    if judges_word(row):
        index = row.word_index
        return (" ".join(words[:index]) + (" " if index else ""), words[index],
                (" " if index + 1 < len(words) else "") + " ".join(words[index + 1:]))
    if text.carrier is None:
        raise ValueError(f"{row.site.site_id}: a site's text has no carrier")
    word, char = text.carrier
    return (" ".join(words[:word]) + (" " if word else "") + words[word][:char],
            words[word][char],
            words[word][char + 1:] + (" " if word + 1 < len(words) else "")
            + " ".join(words[word + 1:]))


def queue(
    rows: list[SessionSite], items: list[EditCheckSite], words: list[WordSite],
    keep_item_order: bool = False,
) -> list[Row]:
    """The order the page asks in: the sites and edit-check items in one seeded order of
    their ids, then the sampled words in theirs. A sampled word is shown whole, so it comes
    after every row whose answer its text could show.

    ``keep_item_order`` serves the edit-check items in the order their worklist lists them,
    after the shuffled sites: the planted blind check (#343) orders them so a plant and its
    decoy are never adjacent, and the seeded shuffle would undo that. A worklist that needs
    the order is refused without it."""
    check_page_order((item.site for item in items), keep_item_order)
    if keep_item_order:
        return [*shuffled(rows), *items, *shuffled(words)]
    return [*shuffled([*rows, *items]), *shuffled(words)]


def queue_panel(rows: list[PanelRow]) -> list[PanelRow]:
    """The truth panel's one queue: the site questions in a seeded order of their ids, then the
    word questions. The worklist's own order says nothing (and a re-draw may change it)."""
    words = [row for row in rows if judges_word(row)]
    return [*shuffled([row for row in rows if not judges_word(row)]), *shuffled(words)]


def page_key(site_id: str) -> str:
    """The opaque key the page addresses a site by: stable, and says nothing about it."""
    return hashlib.sha256(f"{SALT}:page:{site_id}".encode("utf-8")).hexdigest()[:16]


def encode_wav(samples: np.ndarray) -> bytes:
    """A mono 16 kHz 16-bit PCM RIFF file for ``samples``, built in memory. Values are
    clipped before scaling so a peak above unity rails instead of wrapping in sign."""
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(TARGET_SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())
    return buffer.getvalue()


def verify_audio(
    rows: list[SessionSite | WordSite], registry: dict[str, StagedClip], audio_dir: Path
) -> None:
    """Fail unless every clip the worklist and the word sample play is in the registry under
    the checksum their rows record, every excerpt lies inside its clip, and ``audio_dir``
    holds exactly that file (checksum and length)."""
    by_clip: dict[str, list[SessionSite | WordSite]] = {}
    for row in rows:
        by_clip.setdefault(row.site.audio_filename, []).append(row)
    for name, clip_rows in sorted(by_clip.items()):
        clip = registry.get(name)
        if clip is None:
            raise ValueError(f"{name} is not in the staged-clip registry")
        if {row.site.audio_sha256 for row in clip_rows} != {clip.audio_sha256}:
            raise ValueError(f"{name}: the worklist and the registry disagree on its checksum")
        if any(row.excerpt_end_sample > clip.num_samples for row in clip_rows):
            raise ValueError(f"{name}: an excerpt runs past the end of the clip")
        verify_staged(clip, audio_dir)


def verify_snips(rows: list[CatchLossRow], snips: Mapping[str, Snip]) -> None:
    """Fail unless every row has its snip and the snip was built for this clip and lies
    inside it: a sidecar from another worklist revision never reaches the owner's ear."""
    for row in rows:
        snip = snips.get(row.site.site_id)
        if snip is None:
            raise ValueError(f"the snip file has no snip for {row.site.site_id}")
        if snip.audio_sha256 != row.site.audio_sha256:
            raise ValueError(f"{row.site.site_id}: the snip file was built for another clip")
        if snip.snip_source == ALIGNMENT and snip.end_sample > row.site.end_sample:
            raise ValueError(f"{row.site.site_id}: its snip runs past the clip")


def asks_naturalness(row: Row) -> bool:
    """Whether the page also asks if the row sounds natural: the synthetic-edit check."""
    return isinstance(row, EditCheckSite)


def stored_answer(row: Row, verdict: Verdict | None) -> object:
    """The stored answer as the page names it in ``previous``: ``None`` for none, the heard
    value, or for an edit-check item ``{"heard", "natural"}``."""
    if verdict is None:
        return None
    if asks_naturalness(row):
        return {"heard": verdict.heard, "natural": verdict.natural}
    return verdict.heard


class StaleAnswer(Exception):
    """The answer replaces one the client did not see: the site was answered since."""


@dataclass
class SessionState:
    """The worklist, the verdicts and the audio. ``verdicts`` is replaced only after the
    file holding it has been rewritten, so the page is never told an answer is saved that
    is not on disk. A verdict for a site outside the worklist (a re-mine dropped it) is kept
    on save and never shown.

    ``review`` is the list of sites queued for another listen (:func:`read_review`): each
    one's note is shown with it, and saving its answer again, changed or not, takes it off
    the list. The listener may also queue or unqueue a site (:meth:`mark_for_review`).

    With ``snips`` (a catch-loss session's sidecar, :mod:`tadabur.word_snips`), a whole-word
    item plays the clip's snip, ``whole=1`` still plays the whole clip, and a verdict records
    whether the whole clip played. The page is told neither: the bounds are the reference
    alignment's, and :meth:`view` is exactly what it is without them.

    ``texts`` is the words of every row whose page shows Uthmani text rather than the
    phoneme reference (:class:`~tadabur.truth_panel_worklist.PanelText`), keyed by site id:
    the truth panel's items and the planted dropped-vowel check's (#343). #88's edit-check
    items are not here and keep their masked reference."""

    rows: list[Row]
    verdicts_path: Path
    audio_dir: Path
    verdicts: dict[str, Verdict] = field(default_factory=dict)
    review_path: Path | None = None
    review: dict[str, str] = field(default_factory=dict)
    snips: Mapping[str, Snip] = field(default_factory=dict)
    texts: Mapping[str, PanelText] = field(default_factory=dict)
    _by_key: dict[str, Row] = field(default_factory=dict)
    _targets: dict[Word, list[Target]] = field(default_factory=dict)
    _served_whole: set[str] = field(default_factory=set)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self._by_key = {page_key(row.site.site_id): row for row in self.rows}
        if len(self._by_key) != len(self.rows):
            raise ValueError("two sites share a page key")
        kinds = [judges_word(row) for row in self.rows]
        if kinds != sorted(kinds):
            raise ValueError("a sampled word is queued before a site whose answer it could show")
        for row in self.rows:
            # A panel item's answer is its own clip's; its page shows the clip's Uthmani words
            # with no marks at all, so registering it would only collide across clips of one ayah.
            if not judges_word(row) and not isinstance(row, PanelRow):
                target = target_of(row)
                self._targets.setdefault(target.word, []).append(target)

    @classmethod
    def load(
        cls, worklist: Path, verdicts: Path, audio_dir: Path, registry: dict[str, StagedClip],
        edit_check: Path | None = None, edit_words: Path = WORDS_PATH,
        words: Path | None = None, review: Path | None = None,
        keep_item_order: bool = False,
        edit_text_of: Callable[[EditCheckSite], PanelText] | None = None,
    ) -> "SessionState":
        """The session's worklist and, with ``edit_check``, the synthetic-edit check and,
        with ``words``, the word sample, in one shuffled queue, once every clip and item
        they play is verified; with ``review``, the sites queued for another listen.

        ``keep_item_order`` queues the edit-check items in their worklist's order instead of
        the seeded shuffle, and a worklist that needs it (the planted blind check, which
        pairs items that must stay apart) is refused without it. ``edit_text_of`` gives a
        planted item's words for the page, defaulting to :func:`tadabur.edit_check.edit_text`:
        the item's Uthmani words with every mark stripped, the truth panel's own text. #88's
        items keep their masked reference and are never asked for text."""
        rows = load_worklist(worklist)
        sampled = [] if words is None else load_words(words)
        verify_audio([*rows, *sampled], registry, audio_dir)
        items = [] if edit_check is None else load_edit_check(edit_check, edit_words)
        verify_edit_check_audio(items, audio_dir)
        provider = edit_text if edit_text_of is None else edit_text_of
        texts = {item.site.site_id: provider(item) for item in items
                 if item.site.stratum == PLANTED_BLIND_CHECK}
        return cls(rows=queue(rows, items, sampled, keep_item_order), verdicts_path=verdicts,
                   audio_dir=audio_dir, verdicts=read_verdicts(verdicts),
                   review_path=review, review={} if review is None else read_review(review),
                   texts=texts)

    @classmethod
    def load_catch_loss(
        cls, worklist: Path, verdicts: Path, clip_cache: Path,
        uthmani_words, review: Path | None = None, snips: Path | None = None,
    ) -> "SessionState":
        """The catch-loss audit's worklist (#225, #257) in its one seeded queue, once every
        look clip is verified against the SHA-256 its row records: the page is asked the
        whole-word question and never sees a stratum, a grade or a weight. With ``snips``,
        each item also plays the excerpt its sidecar records, once every row has one built
        for its clip (:func:`verify_snips`)."""
        rows = read_catch_loss_worklist(worklist, uthmani_words)
        verify_clips(rows, clip_cache)
        sidecar: dict[str, Snip] = {}
        if snips is not None:
            sidecar = read_snips(snips)
            verify_snips(rows, sidecar)
        return cls(rows=queue([], [], rows), verdicts_path=verdicts, audio_dir=clip_cache,
                   verdicts=read_verdicts(verdicts), review_path=review,
                   review={} if review is None else read_review(review), snips=sidecar)

    @classmethod
    def load_panel(
        cls, worklist: Path, verdicts: Path, clip_cache: Path, review: Path | None = None,
        text_of: Callable[[PanelRow], PanelText] | None = None,
    ) -> "SessionState":
        """The owner truth panel's worklist (#339) in its one seeded queue, once every look
        clip is verified against the SHA-256 its row records.

        A site asks which mark was heard; a word item asks whether it was recited correctly.
        The page never sees a stratum, a weight, the teacher's output or the prescribed mark:
        the worklist carries none of them (:mod:`tadabur.truth_panel_worklist`). ``text_of``
        gives an item's words for the page, defaulting to
        :func:`tadabur.truth_panel_worklist.panel_text`: the clip's Uthmani words with every
        mark stripped."""
        rows = read_panel_worklist(worklist)
        verify_clip_digests((row.site.audio_sha256 for row in rows), clip_cache)
        provider = panel_text if text_of is None else text_of
        return cls(rows=queue_panel(rows), verdicts_path=verdicts, audio_dir=clip_cache,
                   verdicts=read_verdicts(verdicts), review_path=review,
                   review={} if review is None else read_review(review),
                   texts={row.site.site_id: provider(row) for row in rows})

    def row(self, key: str) -> Row:
        return self._by_key[key]

    def view(self, row: Row) -> dict:
        """Everything the page may know about one site, and nothing else."""
        text = self.texts.get(row.site.site_id)
        if text is not None:
            before, carrier, after = panel_reference(row, text)
        else:
            before, carrier, after = blind_reference(row, self._targets)
        verdict = self.verdicts.get(row.site.site_id)
        view = {
            "key": page_key(row.site.site_id),
            "mode": row.mode,
            "surah_ayah": row.site.surah_ayah,
            "before": before,
            "carrier": carrier,
            "after": after,
            "choices": list(choices(row)),
            "heard": verdict.heard if verdict else None,
            "note": verdict.note if verdict else "",
            "review": self.review.get(row.site.site_id),
        }
        if asks_naturalness(row):
            view["natural_choices"] = list(NATURALNESS)
            view["natural"] = verdict.natural if verdict else None
        return view

    def payload(self) -> dict:
        """The whole response ``/api/sites`` sends."""
        return {"sites": [self.view(row) for row in self.rows], "progress": self.progress()}

    def record(
        self, key: str, heard: object, note: str, previous: object, natural: object = None
    ) -> Verdict:
        """Persist one answer, replacing ``previous`` (the answer the client last saw for
        the site, as :func:`stored_answer` gives it). ``natural`` is the naturalness answer,
        required for an edit-check item and refused for any other site. Raises ``KeyError``
        for an unknown key, ``ValueError`` for an answer the question does not offer,
        :class:`StaleAnswer` when the stored answer is no longer ``previous``, and
        ``OSError`` when the file cannot be written; nothing changes in any of those cases."""
        row = self.row(key)
        if heard not in choices(row):
            raise ValueError(f"{heard!r} is not an answer to this question")
        if natural not in (NATURALNESS if asks_naturalness(row) else (None,)):
            raise ValueError(f"{natural!r} is not an answer to whether this sounds natural")
        with self._lock:
            stored = self.verdicts.get(row.site.site_id)
            if stored_answer(row, stored) != previous:
                raise StaleAnswer("this site was answered elsewhere since; reload the page")
            verdict = Verdict(site_id=row.site.site_id, heard=heard, note=note, natural=natural,
                              whole_played=self._whole_played(row, stored))
            proposed = {**self.verdicts, verdict.site_id: verdict}
            write_verdicts(proposed, self.verdicts_path)
            self.verdicts = proposed
            if verdict.site_id in self.review:
                reviewed = {k: v for k, v in self.review.items() if k != verdict.site_id}
                try:
                    self._write_review(reviewed)
                except OSError as error:  # the answer is saved; the site may be queued again
                    print(f"review list not rewritten: {error}", flush=True)
                self.review = reviewed
        return verdict

    def _whole_played(self, row: Row, previous: Verdict | None) -> bool | None:
        """Whether the whole clip has played for ``row``: asked for with ``whole=1`` in this
        process (which also rewrites an answer already given, :meth:`_note_whole_played`),
        recorded for the site before (sticky across a re-answer and a restart), or the item's
        snip is the clip itself. ``None`` without a snip sidecar, so a session that does not
        offer the choice keeps its verdict file's old shape."""
        snip = self.snips.get(row.site.site_id)
        if snip is None:
            return None
        return (snip.snip_source == WHOLE_CLIP or row.site.site_id in self._served_whole
                or bool(previous and previous.whole_played))

    def _note_whole_played(self, row: Row) -> None:
        """Rewrite a verdict already given for ``row`` so it records the whole clip that has
        just played: the listener commonly checks an answer with the Whole control after
        saving it, and the readout must count that clip. Called under the lock; a verdict
        that already says so, or none yet, needs nothing. An unwritable file leaves the
        served set intact, so a later answer still records it."""
        stored = self.verdicts.get(row.site.site_id)
        if stored is None or stored.whole_played is True:
            return
        updated = replace(stored, whole_played=True)
        proposed = {**self.verdicts, updated.site_id: updated}
        try:
            write_verdicts(proposed, self.verdicts_path)
        except OSError as error:  # the clip still plays; a re-answer records it too
            print(f"verdict not updated with the whole clip: {error}", flush=True)
            return
        self.verdicts = proposed

    def mark_for_review(self, key: str, queued: bool) -> str | None:
        """Queue the site for another listen with :data:`LISTENER_REVIEW_NOTE`, or take it
        off the list; the site's note on the list afterwards. Raises ``KeyError`` for an
        unknown key and ``OSError`` when the list cannot be written (nothing changes)."""
        site_id = self.row(key).site.site_id
        with self._lock:
            proposed = {k: v for k, v in self.review.items() if k != site_id}
            if queued:
                proposed[site_id] = self.review.get(site_id, LISTENER_REVIEW_NOTE)
            self._write_review(proposed)
            self.review = proposed
        return self.review.get(site_id)

    def _write_review(self, review: Mapping[str, str]) -> None:
        if self.review_path is None:
            raise OSError("this session has no review list (start it with --review)")
        write_review(review, self.review_path)

    def progress(self) -> dict:
        answered = sum(row.site.site_id in self.verdicts for row in self.rows)
        return {"answered": answered, "total": len(self.rows)}

    def audio(self, key: str, whole: bool) -> bytes:
        """The site's excerpt, or its whole segment, as a WAV. A catch-loss item is its whole
        look clip from the cache: the clip's own container and rate (tlog's are not the staged
        16 kHz WAV), and the span its row records is provenance, not a cut. With a snip
        sidecar an item plays its snip instead, unless ``whole`` asks for the clip; serving
        the whole clip is remembered for the item's verdict (:meth:`_whole_played`)."""
        row = self.row(key)
        if isinstance(row, PanelRow):
            source = self.audio_dir / f"{row.site.audio_sha256}.audio"
            samples, _, _ = decode_to_mono_16k_with_rate_and_decoder(read_audio_bytes(source))
            return encode_wav(samples)
        if isinstance(row, CatchLossRow):
            source = self.audio_dir / f"{row.site.audio_sha256}.audio"
            samples, _, _ = decode_to_mono_16k_with_rate_and_decoder(read_audio_bytes(source))
            snip = self.snips.get(row.site.site_id)
            if snip is None:
                return encode_wav(samples)
            if not whole and snip.snip_source == ALIGNMENT:
                return encode_wav(samples[snip.start_sample:snip.end_sample])
            with self._lock:
                self._served_whole.add(row.site.site_id)
                self._note_whole_played(row)
            return encode_wav(samples)
        start, end = (
            (row.site.start_sample, row.site.end_sample)
            if whole else (row.excerpt_start_sample, row.excerpt_end_sample)
        )
        samples, _ = read_audio(self.audio_dir / row.site.audio_filename, start=start,
                                stop=end, dtype="float32")
        return encode_wav(samples)


class SessionHandler(AuditHandler):
    """Routes: the page, the blind site list, site audio, answer submission, and queueing a
    site for another listen."""

    state: SessionState

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler's interface
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path in ("/", "/index.html"):
            self.send_bytes(_PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
        elif parsed.path == "/api/sites":
            self.send_json(self.state.payload())
        elif parsed.path == "/session.mjs":
            self.send_bytes(_SCRIPT_PATH.read_bytes(), "text/javascript; charset=utf-8")
        elif parsed.path == "/api/audio":
            key = (query.get("key") or [""])[0]
            whole = (query.get("whole") or ["0"])[0] == "1"
            try:
                self.send_bytes(self.state.audio(key, whole), "audio/wav")
            except KeyError:
                self.send_json({"error": "unknown site"}, status=404)
        else:
            self.send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler's interface
        route = urlparse(self.path).path
        if route not in ("/api/verdict", "/api/review"):
            self.send_json({"error": "not found"}, status=404)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (TypeError, ValueError):
            self.send_json({"error": "body must be JSON"}, status=400)
            return
        if route == "/api/review":
            self.post_review(payload)
            return
        if not isinstance(payload, dict) or not isinstance(payload.get("note", ""), str):
            self.send_json({"error": "body must be {key, heard, note, previous[, natural]}"},
                           status=400)
            return
        try:
            self.state.record(str(payload.get("key", "")), payload.get("heard"),
                              payload.get("note", ""), payload.get("previous"),
                              payload.get("natural"))
        except StaleAnswer as error:
            self.send_json({"error": str(error)}, status=409)
            return
        except KeyError:
            self.send_json({"error": "unknown site"}, status=404)
            return
        except ValueError as error:
            self.send_json({"error": str(error)}, status=400)
            return
        except OSError as error:
            self.send_json({"error": f"not saved: {error}"}, status=500)
            return
        self.send_json({"progress": self.state.progress()})

    def post_review(self, payload: object) -> None:
        if not isinstance(payload, dict) or not isinstance(payload.get("review"), bool):
            self.send_json({"error": "body must be {key, review: true|false}"}, status=400)
            return
        try:
            note = self.state.mark_for_review(str(payload.get("key", "")), payload["review"])
        except KeyError:
            self.send_json({"error": "unknown site"}, status=404)
            return
        except OSError as error:
            self.send_json({"error": f"not saved: {error}"}, status=500)
            return
        self.send_json({"review": note})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--audio-dir", type=Path, default=None,
                        help="directory holding the staged 16 kHz clips the worklist plays "
                             "and the edit-check items (listening_session fetch); required "
                             "unless --catch-loss is given")
    parser.add_argument("--worklist", type=Path, default=None,
                        help=f"the session's worklist (default: {WORKLIST_PATH.name})")
    parser.add_argument("--catch-loss", type=Path, default=None,
                        help="the catch-loss audit's worklist (#225, #257): its items are "
                             "the queue, not this worklist")
    parser.add_argument("--panel", type=Path, default=None,
                        help="the owner truth panel's blind worklist (#339): its items are "
                             "the queue, served from --clip-cache")
    parser.add_argument("--clip-cache", type=Path, default=None,
                        help="the box's look clip cache (<audio_sha256>.audio), needed with "
                             "--catch-loss or --panel")
    parser.add_argument("--snips", type=Path, default=None,
                        help="a snip sidecar (tadabur.word_snips build) keyed by the "
                             "catch-loss worklist's ids: each item plays its word's excerpt "
                             "and a whole-clip control fetches the clip; needs --catch-loss")
    parser.add_argument("--edit-check", type=Path, default=None,
                        help="the synthetic-edit blind check asked in the same queue "
                             f"(default: {BLIND_CHECK_PATH.name})")
    parser.add_argument("--edit-words", type=Path, default=None,
                        help="the word offsets of the blind check's references")
    parser.add_argument("--keep-edit-order", action="store_true",
                        help="queue the blind check's items in their worklist's order instead "
                             "of the seeded shuffle: the planted blind check (#343) needs it, "
                             "its pairs must stay apart, and it is refused without it")
    parser.add_argument("--words", type=Path, default=None,
                        help="a word sample asked in the same queue (tadabur/ship_a/"
                             "word_sample.jsonl for Ship A's session)")
    parser.add_argument("--verdicts", type=Path, default=None,
                        help="the tracked verdicts JSONL; resumed if present (default: "
                             "listening_session/verdicts.jsonl, or verdicts.jsonl beside "
                             "--catch-loss's or --panel's worklist)")
    parser.add_argument("--review", type=Path, default=None,
                        help="the sites queued for another listen, with a note each; "
                             "created when the listener first queues one (default: "
                             "listening_session/review.jsonl, or review.jsonl beside "
                             "--catch-loss's or --panel's worklist)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1",
                        help="bind address; 0.0.0.0 to answer from a phone on the LAN")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.catch_loss is not None:
        if args.clip_cache is None:
            parser.error("--catch-loss needs --clip-cache")
        if args.panel is not None:
            parser.error("--catch-loss and --panel serve different worklists; give one")
        if args.audio_dir or args.worklist or args.words or args.edit_check or args.edit_words:
            parser.error("--catch-loss serves the audit's worklist from --clip-cache alone; "
                         "--audio-dir, --worklist, --words, --edit-check, --edit-words and "
                         "--keep-edit-order do not apply")
        from .waqf_segments import uthmani_words

        directory = args.catch_loss.parent
        state = SessionState.load_catch_loss(
            args.catch_loss, args.verdicts or directory / "verdicts.jsonl", args.clip_cache,
            uthmani_words, args.review or directory / "review.jsonl", snips=args.snips)
    elif args.panel is not None:
        if args.clip_cache is None:
            parser.error("--panel needs --clip-cache")
        if (args.audio_dir or args.worklist or args.words or args.edit_check
                or args.edit_words or args.snips or args.keep_edit_order):
            parser.error("--panel serves the panel's worklist from --clip-cache alone; "
                         "--audio-dir, --worklist, --words, --edit-check, --edit-words, "
                         "--snips and --keep-edit-order do not apply")
        directory = args.panel.parent
        state = SessionState.load_panel(
            args.panel, args.verdicts or directory / "verdicts.jsonl", args.clip_cache,
            args.review or directory / "review.jsonl")
    else:
        if args.snips is not None:
            parser.error("--snips needs --catch-loss")
        if args.audio_dir is None:
            parser.error("--audio-dir is required unless --catch-loss or --panel is given")
        state = SessionState.load(args.worklist or WORKLIST_PATH,
                                  args.verdicts or VERDICTS_PATH, args.audio_dir,
                                  load_staged_clips(),
                                  args.edit_check or BLIND_CHECK_PATH,
                                  args.edit_words or WORDS_PATH, args.words,
                                  args.review or REVIEW_PATH,
                                  keep_item_order=args.keep_edit_order)
    progress = state.progress()
    print(f"{progress['answered']} of {progress['total']} answered. "
          f"Serving on http://{args.host}:{args.port}/", flush=True)
    serve(SessionHandler, state, args.port, args.host).serve_forever()


if __name__ == "__main__":
    main()
