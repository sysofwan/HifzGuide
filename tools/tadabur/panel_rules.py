"""The real truth panel's flag rule (#339): where the base teacher's decode disagrees here.

The panel's ``teacher_flagged`` stratum is the frame minus the items this rule passes, so the
rule is a **pure function of one frame item** and never of the frame around it: a stratum's
membership must not move when another item joins the slice (:func:`tadabur.truth_panel.draw_panel`
depends on that). The CLI names it ``--flag-rule tadabur.panel_rules:teacher_disagrees_here``.

The teacher's decode and the reference differ almost everywhere in ways Muraja ignores: madd
length, the ghunna letters, the qalqala and sakt marks, the imala fatha. Both sides are therefore
normalised alike (:func:`_normalised`) and the normalised reference is aligned **inside** the
normalised decode with edlib 1.3.9.post1 in ``HW`` (infix) mode, so the speech before and after
the identified word window costs nothing (:func:`_align`).

* A **site** is flagged when its carrier letter is substituted or deleted, when its prescribed
  haraka is substituted or deleted, or — for a prescribed sukun — when the teacher inserted a
  haraka between the carrier and the next reference character.
* A **word** is flagged when a substitution or deletion falls on one of its reference
  characters, or an insertion falls between two reference characters of that word. An insertion
  at a word boundary belongs to neither neighbour.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Mapping, Sequence

import edlib

from .truth_sites import HARAKA_CHARS
from .truth_panel_worklist import WORD

#: The differences Muraja ignores, folded onto what they sound: the ghunna variants onto their
#: base letter, the imala fatha onto a fatha, the wavy-hamza alef onto a hamza, tatweel onto the
#: alef it stretches.
_FOLD = {"ں": "ن", "۾": "م", "۪": "َ", "ٲ": "ء", "ـ": "ا"}
#: Marks with no sound of their own (qalqala, sakt, the small damma): dropped from both sides.
_DROP = frozenset("ڇؙۜ")
#: The madd letters: a run of one of them is the same madd held longer, so it collapses to one.
_MADD = frozenset("اۦۥ")
_HARAKA = frozenset(HARAKA_CHARS.values())
_CIGAR = re.compile(r"(\d+)([=XID])")


def _normalised(text: str) -> tuple[str, list[int]]:
    """``text`` as the rule compares it, with each normalised character's index in ``text``.

    Spaces are dropped (a reference carries them between words, a decode never does), the marks
    Muraja ignores are folded or dropped, and a run of one madd letter collapses to one. The kept
    origin index lets a site or a word be judged by its place in the original reference."""
    chars: list[str] = []
    origins: list[int] = []
    for index, char in enumerate(text):
        if char == " " or char in _DROP:
            continue
        char = _FOLD.get(char, char)
        if char in _MADD and chars and chars[-1] == char:
            continue
        chars.append(char)
        origins.append(index)
    return "".join(chars), origins


def _align(reference: str, decode: str
           ) -> tuple[dict[int, str], dict[int, list[str]], dict[int, str]]:
    """The edit script of ``reference`` inside ``decode``: per reference index and per gap.

    ``edits`` maps a normalised reference index to ``=`` (same), ``X`` (substituted) or ``D``
    (deleted). ``inserts`` maps a normalised reference index to the decode characters inserted
    before it, so ``inserts[i]`` sits between reference ``i - 1`` and ``i``. ``read`` maps a
    reference index the decode keeps (``=`` or ``X``) to the decode character placed there, so
    a caller can read what the decode says at a place and not only whether it agrees. Decode
    outside the aligned window is reported nowhere: that is the extra speech infix mode
    absorbs."""
    if not reference or not decode:
        return ({index: "D" for index in range(len(reference))} if not decode else {}), {}, {}
    result = edlib.align(reference, decode, mode="HW", task="path")
    edits: dict[int, str] = {}
    inserts: dict[int, list[str]] = {}
    read: dict[int, str] = {}
    index = 0
    position = result["locations"][0][0]
    for length, op in _CIGAR.findall(result["cigar"] or ""):
        length = int(length)
        if op == "D":  # extra decode characters: a teacher insertion before reference ``index``
            inserts.setdefault(index, []).extend(decode[position:position + length])
            position += length
            continue
        if op == "I":  # reference characters the decode lacks: deletions
            for _ in range(length):
                edits[index] = "D"
                index += 1
            continue
        for offset in range(length):  # ``=`` or ``X``: the reference character is in the decode
            edits[index] = op
            read[index] = decode[position + offset]
            index += 1
        position += length
    return edits, inserts, read


def _position(origins: Sequence[int], original: int) -> int | None:
    """The normalised index of reference character ``original``, or ``None`` if it was dropped."""
    index = bisect.bisect_left(origins, original)
    return index if index < len(origins) and origins[index] == original else None


def _site_disagrees(item: Mapping, origins: Sequence[int], edits: Mapping[int, str],
                    inserts: Mapping[int, list[str]]) -> bool:
    """The carrier, the prescribed haraka, or a haraka the teacher put on a prescribed sukun."""
    carrier = _position(origins, item["reference_index"])
    if carrier is None:
        raise ValueError(f"the site's carrier {item['reference_index']} is not in its reference")
    if edits.get(carrier, "=") in "XD":
        return True
    following = carrier + 1
    if following == len(origins):
        return False
    if item["prescribed"] in HARAKA_CHARS:
        return edits.get(following, "=") in "XD"
    return any(char in _HARAKA for char in inserts.get(following, ()))


def _word_disagrees(item: Mapping, origins: Sequence[int], edits: Mapping[int, str],
                    inserts: Mapping[int, list[str]]) -> bool:
    """A substitution or deletion on the word, or an insertion between two of its characters."""
    offsets = item["word_offsets"]
    start, stop = offsets[item["word_index"]], offsets[item["word_index"] + 1]
    for index, origin in enumerate(origins):
        if start <= origin < stop and edits.get(index, "=") in "XD":
            return True
    for gap, chars in inserts.items():
        if chars and 0 < gap < len(origins) and start <= origins[gap - 1] and origins[gap] < stop:
            return True
    return False


def teacher_disagrees_here(item: Mapping) -> bool:
    """Whether the base teacher's decode disagrees with the reference at the item's place.

    ``item`` is one :func:`tadabur.truth_panel.build_frame` item: ``kind``, ``teacher``,
    ``reference`` and ``word_offsets``, plus the site's ``reference_index`` and ``prescribed`` or
    the word's ``word_index``. Nothing else is read and nothing is written."""
    reference, origins = _normalised(item["reference"])
    decode, _ = _normalised(item["teacher"])
    edits, inserts, _ = _align(reference, decode)
    if item["kind"] == WORD:
        return _word_disagrees(item, origins, edits, inserts)
    return _site_disagrees(item, origins, edits, inserts)


def teacher_reading(item: Mapping) -> str | None:
    """What the base teacher's decode hears at the item's place, in the panel's answer words.

    The same item shape :func:`teacher_disagrees_here` reads. A **site** reads the mark the
    decode holds where the reference's prescribed haraka sits -- one of ``fatha``/``damma``/
    ``kasra``/``sukun`` -- or the haraka it inserted on a prescribed sukun; ``"sukun"`` when the
    decode drops the mark, and ``None`` when the carrier itself is missing or substituted, so
    the place is not heard at all. A **word** reads ``"correct"`` when no substitution,
    deletion or insertion touches it and ``"mistake"`` otherwise, i.e. the word rule's answer.
    """
    if item["kind"] == WORD:
        return "mistake" if teacher_disagrees_here(item) else "correct"
    reference, origins = _normalised(item["reference"])
    decode, _ = _normalised(item["teacher"])
    edits, inserts, read = _align(reference, decode)
    carrier = _position(origins, item["reference_index"])
    if carrier is None:
        raise ValueError(f"the site's carrier {item['reference_index']} is not in its reference")
    if edits.get(carrier, "=") in "XD":
        return None
    following = carrier + 1
    if item["prescribed"] in HARAKA_CHARS:
        char = read.get(following)
        return "sukun" if char is None else _mark_name(char)
    inserted = [char for char in inserts.get(following, ()) if char in _HARAKA]
    return _mark_name(inserted[0]) if inserted else "sukun"


def _mark_name(char: str | None) -> str | None:
    """The panel's name for a haraka character, or ``None`` for anything else."""
    return next((name for name, value in HARAKA_CHARS.items() if value == char), None)
