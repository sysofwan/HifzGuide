"""The owner truth panel's blind worklist as the listening UI reads it (#339).

:func:`tadabur.truth_panel.run_draw` writes ``worklist.jsonl``; the #61 UI serves it from the
look clip cache, asking each drawn item its question. This module is that file's shape and the
checks the UI runs before the owner hears anything.

The page is told only what a row holds: an opaque id, the ayah, the reference, the word offsets,
the place questioned and the clip's SHA-256. The stratum, the sampling weight, the teacher's
output and the prescribed mark live in the draw's ``draw.json`` and never reach this file, so
:func:`read_panel_worklist` refuses a row carrying any other field rather than serve a leak.
"""

from __future__ import annotations

import json
import re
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
    :attr:`PanelClip.reference_index` places its carrier, and the answer of every site in a
    shared word is hidden from the page; a word item highlights ``word_index`` whole.
    """

    site: PanelClip
    mode: str
    kind: str
    word_offsets: tuple[int, ...]
    word_index: int | None

    @property
    def word_start(self) -> int:
        return 0  # the reference is the whole clip

    @property
    def word_span(self) -> tuple[int, int]:
        if self.word_index is None:
            raise ValueError("a site row highlights its carrier, not a whole word")
        return self.word_offsets[self.word_index], self.word_offsets[self.word_index + 1]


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


def read_panel_worklist(path: Path) -> list[PanelRow]:
    """The panel's worklist as the UI's rows, each row's shape and place checked."""
    rows: list[PanelRow] = []
    for lineno, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        where = f"{path}:{lineno}"
        data = json.loads(raw)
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
        rows.append(PanelRow(
            site=PanelClip(data["id"], data["surah_ayah"], data["reference"],
                           data["audio_sha256"], index if kind == SITE else None),
            mode=data["mode"], kind=kind, word_offsets=offsets,
            word_index=index if kind == WORD else None))
    if len({row.site.site_id for row in rows}) != len(rows):
        raise ValueError(f"{path}: two worklist rows share an id")
    return rows
