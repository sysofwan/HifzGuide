"""The owner truth panel's blind worklist as the listening UI reads it (#339).

:func:`tadabur.truth_panel.run_draw` writes ``worklist.jsonl``; the #61 UI serves it from the
look clip cache, asking each drawn item its question. This module is that file's shape and the
checks the UI runs before the owner hears anything.

The page is told only what a row holds: an opaque id, the ayah, the word offsets, the place
questioned and the clip's SHA-256. The stratum, the sampling weight, the teacher's output and the
prescribed mark live in the draw's ``draw.json`` and never reach this file, so
:func:`read_panel_worklist` refuses a row carrying any other field rather than serve a leak.

The reference in a row is the phonetizer's, not the mushaf's text: :func:`panel_text` turns it
back into the clip's Uthmani words — the one window of the ayah the reference was realized from
— and :func:`without_tashkeel` strips every mark from them. The page shows that regular Quran
text, never the reference, so nothing on it can spell out the haraka a site asks about.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .listening_session import TASHKEEL_MODE
from .word_sample import WORD_MODE

#: The two item kinds: a mid-word sukun or haraka site, and a word holding no such site.
SITE = "site"
WORD = "word"
#: The question each kind asks, as the page names it.
QUESTION = {SITE: TASHKEEL_MODE, WORD: WORD_MODE}

#: What a site row holds, exactly.
SITE_FIELDS = frozenset({"id", "kind", "mode", "surah_ayah", "reference", "word_offsets",
                         "reference_index", "audio_sha256"})
#: What a word row holds, exactly.
WORD_FIELDS = frozenset({"id", "kind", "mode", "surah_ayah", "reference", "word_offsets",
                         "word_index", "audio_sha256"})
_FIELDS = {SITE: SITE_FIELDS, WORD: WORD_FIELDS}
#: The field naming the place questioned, per kind.
_INDEX_FIELD = {SITE: "reference_index", WORD: "word_index"}
_DIGEST = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class PanelClip:
    """One worklist row's clip and its provenance, as the panel's questions need it."""

    site_id: str
    surah_ayah: str
    reference: str
    audio_sha256: str
    reference_index: int | None


@dataclass(frozen=True)
class PanelRow:
    """One worklist item as the #61 UI asks it: a site's mark, or a word's recitation.

    ``site_id`` is the worklist's id, so the readout joins the verdicts to the draw. A site's
    :attr:`PanelClip.reference_index` places its carrier, and its page marks that one letter of
    :func:`panel_text`; a word item marks ``word_index`` whole.
    """

    site: PanelClip
    mode: str
    kind: str
    word_offsets: tuple[int, ...]
    word_index: int | None


#: The Quranic annotation signs (U+06D6–U+06ED): small marks and symbols the page must not
#: show, a few of which are not combining (category Lm or So).
_QURANIC_SIGNS = ("\u06d6", "\u06ed")
#: The tatweel elongation: a stretch, not a letter.
_TATWEEL = "\u0640"


def _is_mark(char: str) -> bool:
    """Whether ``char`` is a mark the page hides: a combining mark (haraka, sukun, shadda,
    tanween, dagger alif, a Quranic sign), a Quranic annotation sign, or a tatweel."""
    return (unicodedata.category(char) == "Mn" or _QURANIC_SIGNS[0] <= char <= _QURANIC_SIGNS[1]
            or char == _TATWEEL)


def without_tashkeel(text: str) -> str:
    """``text`` with every mark removed, only its base letters left: what the page shows."""
    return "".join(char for char in text if not _is_mark(char))


@dataclass(frozen=True)
class PanelText:
    """An item's words as the blind page shows them: Uthmani base letters, no tashkeel at all.

    ``carrier`` is where a site's letter sits, ``(word, character)`` into ``words``; a word item
    marks its whole word and has none.
    """

    words: tuple[str, ...]
    carrier: tuple[int, int] | None


def reference_window(row: PanelRow) -> tuple[int, tuple[str, ...], Any]:
    """The window of the item's ayah its reference was realized from: start, words, realization.

    The worklist does not record where the window starts in its ayah, so it is recovered as the
    window whose phonetization is exactly the row's reference — the reference was realized from
    that window (:func:`tadabur.truth_panel.run_draw`'s provider). A row that no window
    reproduces, or that more than one does, refuses rather than claim either."""
    from hafs_phonetizer import phonetize  # lazy: quran-transcript
    from .waqf_segments import uthmani_words

    words = tuple(uthmani_words(row.site.surah_ayah))
    count = len(row.word_offsets) - 1
    matches: list[tuple[int, tuple[str, ...], Any]] = []
    for start in range(len(words) - count + 1):
        window = words[start:start + count]
        try:
            realized = phonetize(" ".join(window))
        except (KeyError, IndexError, ValueError):
            continue  # the phonetizer refuses some words; the drawn window is not one
        if realized.phonemes == row.site.reference:
            matches.append((start, window, realized))
            if len(matches) > 1:
                break
    if len(matches) != 1:
        raise ValueError(
            f"{row.site.site_id}: {len(matches)} windows of {row.site.surah_ayah} phonetize to "
            f"its {count}-word reference")
    return matches[0]


def panel_text(row: PanelRow) -> PanelText:
    """The item's words for the page: the Uthmani window its clip recites, every mark stripped."""
    _, window, realized = reference_window(row)
    shown = tuple(without_tashkeel(word) for word in window)
    carrier = None if row.word_index is not None else _carrier(row, window, realized)
    return PanelText(shown, carrier)


def _carrier(row: PanelRow, window: tuple[str, ...],
             realized: Any) -> tuple[int, int]:
    """Where the row's reference index sits in the shown words: ``(word, character)``."""
    index = row.site.reference_index
    source = next((i for i, mapping in enumerate(realized.mappings)
                   if not mapping.deleted and mapping.pos[0] <= index < mapping.pos[1]), None)
    if source is None:
        raise ValueError(f"{row.site.site_id}: the phonetizer gives no letter at {index}")
    word, char = _input_place(window, source)
    while char and _is_mark(window[word][char]):
        char -= 1  # a geminate's second half maps to the shadda: show the letter itself
    if _is_mark(window[word][char]):
        raise ValueError(f"{row.site.site_id}: no letter carries reference index {index}")
    return word, len(without_tashkeel(window[word][:char]))


def _input_place(window: tuple[str, ...], source: int) -> tuple[int, int]:
    """The word and character of ``source`` in ``" ".join(window)``, the phonetizer's input."""
    cursor = 0
    for word, text in enumerate(window):
        if cursor <= source < cursor + len(text):
            return word, source - cursor
        cursor += len(text) + 1  # the joining space
    raise ValueError("the phonetizer's letter is not inside the window's words")


def blind_row(item: dict) -> dict:
    """One drawn frame item (:func:`tadabur.truth_panel.build_frame`) as a worklist row."""
    index = item["reference_index"] if item["kind"] == SITE else item["word_index"]
    return {
        "id": item["item_id"],
        "kind": item["kind"],
        "mode": item["question"],
        "surah_ayah": item["assigned_label"],
        "reference": item["reference"],
        "word_offsets": list(item["word_offsets"]),
        "audio_sha256": item["audio_sha256"],
        _INDEX_FIELD[item["kind"]]: index,
    }


def _checked_offsets(data: dict[str, Any], where: str) -> tuple[int, ...]:
    offsets = data["word_offsets"]
    if not isinstance(offsets, list) or len(offsets) < 2 \
            or not all(isinstance(value, int) and not isinstance(value, bool) for value in offsets):
        raise ValueError(f"{where}: word_offsets are at least two integers")
    if offsets[0] != 0 or offsets[-1] != len(data["reference"]) \
            or any(b <= a for a, b in zip(offsets, offsets[1:])):
        raise ValueError(f"{where}: word_offsets do not partition the reference")
    return tuple(offsets)


def _checked_index(data: dict[str, Any], kind: str, offsets: tuple[int, ...],
                   where: str) -> int:
    index = data[_INDEX_FIELD[kind]]
    if not isinstance(index, int) or isinstance(index, bool):
        raise ValueError(f"{where}: {kind}_index is an integer")
    limit = len(data["reference"]) if kind == SITE else len(offsets) - 1
    if not 0 <= index < limit:
        raise ValueError(f"{where}: {kind}_index {index} is outside the reference")
    return index


def parse_panel_row(data: object, where: str) -> PanelRow:
    """One worklist row, its shape and place checked, as the UI's row."""
    if not isinstance(data, dict) or data.get("kind") not in _FIELDS:
        raise ValueError(f"{where}: a worklist row is an object with kind site or word")
    kind = data["kind"]
    if set(data) != _FIELDS[kind]:
        raise ValueError(f"{where}: a {kind} row is exactly {sorted(_FIELDS[kind])}")
    if data["mode"] != QUESTION[kind]:
        raise ValueError(f"{where}: a {kind} row asks {QUESTION[kind]}, not {data['mode']!r}")
    if not isinstance(data["id"], str) or not data["id"] \
            or not isinstance(data["surah_ayah"], str) or not data["surah_ayah"] \
            or not isinstance(data["reference"], str) or not data["reference"]:
        raise ValueError(f"{where}: id, surah_ayah and reference are non-empty strings")
    if not isinstance(data["audio_sha256"], str) \
            or not _DIGEST.fullmatch(data["audio_sha256"]):
        raise ValueError(f"{where}: audio_sha256 is a SHA-256")
    offsets = _checked_offsets(data, where)
    index = _checked_index(data, kind, offsets, where)
    return PanelRow(
        site=PanelClip(data["id"], data["surah_ayah"], data["reference"],
                       data["audio_sha256"], index if kind == SITE else None),
        mode=data["mode"], kind=kind, word_offsets=offsets,
        word_index=index if kind == WORD else None)


def read_panel_worklist(path: Path) -> list[PanelRow]:
    """The panel's worklist as the UI's rows, each row's shape and place checked."""
    rows: list[PanelRow] = []
    for lineno, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        rows.append(parse_panel_row(json.loads(raw), f"{path}:{lineno}"))
    if len({row.site.site_id for row in rows}) != len(rows):
        raise ValueError(f"{path}: two worklist rows share an id")
    return rows
