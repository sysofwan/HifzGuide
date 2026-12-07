"""Who the owner admitted among the eval half's planted pairs (#343).

The owner's blind sitting judges each item once: what was heard at the carrier, and whether
it sounds natural. The admission rule (architect r8 ruling 5, owner-confirmed 2026-12-05):

* a **plant** is admitted when the owner heard ``sukun`` and natural is not ``unnatural``;
* a **decoy** is admitted when the owner heard its prescribed haraka and natural is not
  ``unnatural``;
* ``unclear`` admits neither item;
* a **pair** is admitted only when both items are.

A rejected item or pair is counted, never relabelled, and a verdict that does not exist yet
(or is still ``pending``) leaves the denominators. The admission rate (admitted pairs / heard
pairs) measures how valid the generator is; the train half's admission is decided later from
the plants' rate (ruling 6, :mod:`tadabur.planted_edits`'s #346 prerequisite).

This reads the eval half of the manifest (:func:`tadabur.planted_edits.read_items`) joined to
the blind worklist (``blind_check.jsonl``) by output file and checksum, and the verdicts
(``verdicts.jsonl``) by site id, and writes ``admission.json``. Besides the ruling-5 cells it
splits them by the planted vowel's :func:`vowel_position` in its word (the owner's first/middle/
last hypothesis), by what the plants were heard as, and by the verdict notes that deny the
recitation is Hafs. The train half is never read.

Usage (from ``tools/``)::

  python -m tadabur.planted_edits_admission [--out admission.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from training.tashkeel_eval import write_text_atomically

from .listening_session import NATURALNESS, UNNATURAL, Verdict, hearable, read_verdicts
from .owner_notes import HAFS, says
from .planted_edits import EVAL, PLANTS_PATH, PLANTED_EDITS_DIR, WORKLIST_PATH, read_items
from .synthetic_edit_plan import DECOY, EDIT
from .truth_sites import HARAKA_CHARS, PENDING, SUKUN, UNCLEAR, TruthSite, load_truth_sites

VERDICTS_PATH = PLANTED_EDITS_DIR / "verdicts.jsonl"
ADMISSION_PATH = PLANTED_EDITS_DIR / "admission.json"

ROLES = (EDIT, DECOY)
#: The harakat a source pair may crop, in the order the readout lists them.
HARAKAS = ("fatha", "kasra", "damma")
#: Why the owner did not admit an answered item, after ``unclear``: the wrong mark was heard.
WRONG_MARK = "wrong_mark"
#: The rejection reasons, in the order an item is tested for them (:meth:`Judged.rejection`).
REASONS = (UNCLEAR, WRONG_MARK, UNNATURAL)
#: Where the planted vowel sits among its word's harakat, in the order the readout lists them.
POSITIONS = ("first", "middle", "last")
#: The answers a plant's carrier may have been heard as, in the page's order.
HEARD_ANSWERS = (SUKUN, *HARAKAS, UNCLEAR, PENDING)
#: A vowel of the reference: one of the three harakat.
VOWELS = frozenset(HARAKA_CHARS.values())


def vowel_position(item: dict) -> str:
    """Where the item's planted vowel sits in its word: ``first``, ``middle`` or ``last``.

    The word is the ``word_offsets`` span that holds the carrier (the offsets are word
    starts), and its vowels are the harakat in that span; the planted vowel is the character
    after the carrier. A word with one vowel reads as ``first`` (it is both first and last).
    The site window ``C0 V0 C1 V1 C2 V2`` lies inside one word, so every site this generator
    makes has a vowel on either side of V1 and is a ``middle`` one.
    """
    reference, index = item["reference"], item["reference_index"]
    offsets = item["word_offsets"]
    word = bisect_right(offsets, index) - 1
    start, end = offsets[word], offsets[word + 1]
    vowels = [position for position in range(start, end) if reference[position] in VOWELS]
    crop = index + 1
    if crop not in vowels:
        raise ValueError(f"the crop after {index} is no haraka of the word at {start}")
    rank = vowels.index(crop)
    if rank == 0:
        return "first"
    if rank == len(vowels) - 1:
        return "last"
    return "middle"


def _rate(hits: int, total: int) -> float | None:
    return round(hits / total, 4) if total else None


@dataclass(frozen=True)
class Judged:
    """One eval item: its manifest row, the blind-check site that served it, and the verdict."""

    item: dict
    site: TruthSite
    verdict: Verdict | None

    @property
    def role(self) -> str:
        return self.item["role"]

    @property
    def position(self) -> str:
        """Where the planted vowel sits in its word (:func:`vowel_position`)."""
        return vowel_position(self.item)

    @property
    def heard_as_prescribed(self) -> bool:
        """The owner heard the haraka the source reference prescribes, not the sukun."""
        return self.verdict is not None and self.verdict.heard == self.site.mark

    @property
    def answered(self) -> bool:
        return self.verdict is not None and self.verdict.heard != PENDING

    @property
    def heard(self) -> str:
        """The answer at the carrier, or ``pending`` while unanswered."""
        return self.verdict.heard if self.answered else PENDING

    def rejection(self) -> str | None:
        """Why the item is not admitted: the first rule of ruling 5 it fails, or ``None``.

        ``pending`` is not a rejection: an unanswered item is what :attr:`answered`
        is false for."""
        verdict = self.verdict
        if verdict is None or verdict.heard == PENDING:
            return PENDING
        if verdict.heard == UNCLEAR:
            return UNCLEAR
        if verdict.heard != (SUKUN if self.role == EDIT else self.site.mark):
            return WRONG_MARK
        if verdict.natural == UNNATURAL:
            return UNNATURAL
        return None


def judged_items(
    items: Iterable[dict], sites: Iterable[TruthSite], verdicts: Mapping[str, Verdict]
) -> list[Judged]:
    """The eval half's items joined to their sites and verdicts, or ``ValueError``.

    Each site must be served by exactly one eval item that renders the same file and
    checksum, and the site's mark must be the haraka its source reference prescribes at the
    carrier. A verdict must answer both questions for the site's mark; one for a site the
    blind check does not name is refused. A site with no verdict (or one still ``pending``)
    stays in the result unanswered.
    """
    by_output: dict[str, dict] = {}
    for item in items:
        if item["split"] != EVAL:
            continue
        name = item["output"]["audio_filename"]
        if name in by_output:
            raise ValueError(f"{name}: two eval manifest items render this file")
        by_output[name] = item
    sites = list(sites)
    if extra := sorted(set(verdicts) - {site.site_id for site in sites}):
        raise ValueError(f"{extra[0]}: a verdict for a site the blind check does not name")
    judged = []
    for site in sites:
        item = by_output.get(site.audio_filename)
        if item is None or item["output"]["audio_sha256"] != site.audio_sha256:
            raise ValueError(f"{site.site_id}: no eval item renders {site.audio_filename}")
        if site.prescribed != site.mark:
            raise ValueError(f"{site.site_id}: prescribes {site.prescribed!r}, marked "
                             f"{site.mark!r}")
        carrier = item["reference"][item["reference_index"] + 1]
        if HARAKA_CHARS.get(site.mark) != carrier:
            raise ValueError(f"{site.site_id}: its mark is not the reference's at the carrier")
        verdict = verdicts.get(site.site_id)
        if verdict is not None and verdict.heard != PENDING and (
                verdict.heard not in hearable(site.mark)
                or verdict.natural not in NATURALNESS):
            raise ValueError(f"{site.site_id}: the verdict does not answer both questions")
        judged.append(Judged(item, site, verdict))
    if unserved := sorted(set(by_output) - {site.audio_filename for site in sites}):
        raise ValueError(f"{unserved[0]}: no blind-check site serves this eval item")
    return judged


def _cell(judged: Iterable[Judged]) -> dict:
    """``heard``/``admitted``/``admission_rate`` of one role, its rejection reasons and its
    pending count. ``heard`` is the answered items: a pending item is no denominator."""
    judged = list(judged)
    answered = [item for item in judged if item.answered]
    rejected = Counter(reason for item in answered
                       if (reason := item.rejection()) is not None)
    admitted = len(answered) - sum(rejected.values())
    return {
        "heard": len(answered),
        "admitted": admitted,
        "admission_rate": _rate(admitted, len(answered)),
        "pending": len(judged) - len(answered),
        "rejected": {reason: rejected[reason] for reason in REASONS},
    }


def _pair_cell(pairs: Iterable[Mapping[str, Judged]]) -> dict:
    """The pair counts: ``pairs`` made, ``heard`` with both items answered, ``admitted``."""
    pairs = list(pairs)
    heard = [pair for pair in pairs if all(item.answered for item in pair.values())]
    admitted = [pair for pair in heard
                if all(item.rejection() is None for item in pair.values())]
    return {"pairs": len(pairs), "heard": len(heard), "admitted": len(admitted),
            "admission_rate": _rate(len(admitted), len(heard))}


def _not_hafs(judged: list[Judged], pairs: Mapping[str, Mapping[str, Judged]]) -> dict:
    """The items whose verdict note denies the recitation is Hafs, and how they were judged.

    The notes are read with the canonical :func:`tadabur.owner_notes.says`; an ambiguous note
    is neither Hafs nor not-Hafs. Nothing is excluded: the owner's admission rule does not
    read these notes, so this only splits the same counts.
    """
    noted = [item for item in judged
             if item.verdict is not None and says(item.verdict.note, HAFS) is False]
    noted_ids = {item.item["pair_id"] for item in noted}
    noted_pairs = [roles for pair_id, roles in pairs.items() if pair_id in noted_ids]

    def count(role: str) -> dict:
        group = [item for item in noted if item.role == role]
        return {"noted": len(group),
                "admitted": sum(item.rejection() is None for item in group)}

    return {"items": len(noted),
            "plants": count(EDIT),
            "decoys": count(DECOY),
            "pairs": {"noted": len(noted_pairs),
                      "admitted": sum(all(item.rejection() is None
                                          for item in roles.values())
                                      for roles in noted_pairs)}}


def admission(
    items: Iterable[dict], sites: Iterable[TruthSite], verdicts: Mapping[str, Verdict]
) -> dict:
    """The eval half's admission: pair, plant and decoy counts and rates, each rejection
    reason, the same per haraka (fatha/kasra/damma), the same by the planted vowel's
    position, the plants' heard answers, and the not-Hafs notes' items and pairs."""
    judged = judged_items(items, sites, verdicts)
    pairs: dict[str, dict[str, Judged]] = {}
    for item in judged:
        roles = pairs.setdefault(item.item["pair_id"], {})
        if item.role in roles:
            raise ValueError(f"{item.item['pair_id']}: a second {item.role}")
        roles[item.role] = item
    for pair_id, roles in pairs.items():
        if set(roles) != set(ROLES):
            raise ValueError(f"{pair_id}: has {sorted(roles)}, not one plant and one decoy")
        if roles[EDIT].site.mark not in HARAKA_CHARS:
            raise ValueError(f"{pair_id}: crops {roles[EDIT].site.mark!r}, not a haraka")

    def roles_of(role: str, haraka: str | None = None) -> list[Judged]:
        return [item for item in judged
                if item.role == role and (haraka is None or item.site.mark == haraka)]

    def pairs_of(haraka: str | None = None) -> list[dict[str, Judged]]:
        return [roles for roles in pairs.values()
                if haraka is None or roles[EDIT].site.mark == haraka]

    def positions_of(role: str, position: str) -> list[Judged]:
        return [item for item in judged if item.role == role and item.position == position]

    def plants_heard(heard: str) -> dict:
        group = [item for item in roles_of(EDIT) if item.heard == heard]
        return {"plants": len(group),
                "admitted": sum(item.rejection() is None for item in group),
                "heard_as_prescribed": sum(item.heard_as_prescribed for item in group)}

    return {
        "pairs": _pair_cell(pairs_of()),
        "plants": _cell(roles_of(EDIT)),
        "decoys": _cell(roles_of(DECOY)),
        "by_haraka": {
            haraka: {"pairs": _pair_cell(pairs_of(haraka)),
                     "plants": _cell(roles_of(EDIT, haraka)),
                     "decoys": _cell(roles_of(DECOY, haraka))}
            for haraka in HARAKAS
        },
        "by_position": {
            position: {
                "plant_count": len(positions_of(EDIT, position)),
                "pairs": _pair_cell([roles for roles in pairs.values()
                                     if roles[EDIT].position == position]),
                "plants": _cell(positions_of(EDIT, position)),
                "decoys": _cell(positions_of(DECOY, position)),
            }
            for position in POSITIONS
        },
        "plants_by_heard": {heard: plants_heard(heard) for heard in HEARD_ANSWERS},
        "not_hafs": _not_hafs(judged, pairs),
    }


def read_admission(
    verdicts_path: Path = VERDICTS_PATH, worklist_path: Path = WORKLIST_PATH,
    plants_path: Path = PLANTS_PATH,
) -> dict:
    """The committed record for the verdicts at ``verdicts_path``: the admission plus the
    verdicts file's checksum."""
    return {
        "verdicts_sha256": hashlib.sha256(verdicts_path.read_bytes()).hexdigest(),
        **admission(read_items(plants_path), load_truth_sites(worklist_path),
                    read_verdicts(verdicts_path)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--verdicts", type=Path, default=VERDICTS_PATH)
    parser.add_argument("--worklist", type=Path, default=WORKLIST_PATH)
    parser.add_argument("--plants", type=Path, default=PLANTS_PATH)
    parser.add_argument("--out", type=Path, default=ADMISSION_PATH,
                        help="the admission record (default: the committed admission.json)")
    args = parser.parse_args()
    record = read_admission(args.verdicts, args.worklist, args.plants)
    write_text_atomically(args.out, json.dumps(
        record, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    pairs = record["pairs"]
    print(f"Admitted {pairs['admitted']} of {pairs['heard']} heard eval pairs "
          f"({pairs['admission_rate']}); plants {record['plants']['admitted']}/"
          f"{record['plants']['heard']}, decoys {record['decoys']['admitted']}/"
          f"{record['decoys']['heard']}")


if __name__ == "__main__":
    main()
