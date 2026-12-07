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
pairs) measures how valid the generator is. v1 failed it (0/116 pairs, 2026-12-06), and the
train half is suspended: v1 plants are not training material (architect plant-edits r1).

This reads the eval half of the manifest (:func:`tadabur.planted_edits.read_items`) joined to
the blind worklist (``blind_check.jsonl``) by output file and checksum, and the verdicts
(``verdicts.jsonl``) by site id, and writes ``admission.json``. The train half is never read.

Usage (from ``tools/``)::

  python -m tadabur.planted_edits_admission [--out admission.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from training.tashkeel_eval import write_text_atomically

from .listening_session import NATURALNESS, UNNATURAL, Verdict, hearable, read_verdicts
from .planted_edits import (
    EVAL,
    PLANTS_PATH,
    PLANTED_EDITS_DIR,
    SALT,
    WORKLIST_PATH,
    read_items,
)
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
    def answered(self) -> bool:
        return self.verdict is not None and self.verdict.heard != PENDING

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
    items: Iterable[dict], sites: Iterable[TruthSite], verdicts: Mapping[str, Verdict],
    split: str = EVAL,
) -> list[Judged]:
    """The ``split`` half's items joined to their sites and verdicts, or ``ValueError``.

    Each site must be served by exactly one item of that split that renders the same file and
    checksum, and the site's mark must be the haraka its source reference prescribes at the
    carrier. A verdict must answer both questions for the site's mark; one for a site the
    blind check does not name is refused. A site with no verdict (or one still ``pending``)
    stays in the result unanswered.
    """
    by_output: dict[str, dict] = {}
    for item in items:
        if item["split"] != split:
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
        if (site.reference, site.reference_index) != (item["reference"],
                                                      item["reference_index"]):
            raise ValueError(f"{site.site_id}: the blind check and the manifest disagree on "
                             "its reference")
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


def admission(
    items: Iterable[dict], sites: Iterable[TruthSite], verdicts: Mapping[str, Verdict],
    split: str = EVAL,
) -> dict:
    """The ``split`` half's admission: pair, plant and decoy counts and rates, each rejection
    reason, and the same per haraka (fatha/kasra/damma)."""
    return _admission(judged_items(items, sites, verdicts, split))


def _admission(judged: list[Judged]) -> dict:
    """The counts of an already validated ``judged`` sitting."""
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
    }


def read_admission(
    verdicts_path: Path = VERDICTS_PATH, worklist_path: Path = WORKLIST_PATH,
    plants_path: Path = PLANTS_PATH, split: str = EVAL, salt: str = SALT,
) -> dict:
    """The committed record for the verdicts at ``verdicts_path``: the admission plus the
    verdicts file's checksum. ``split`` and ``salt`` select the manifest half and the work
    whose item ids and opaque file names it uses (v1's by default; #379's pilot passes
    ``TRAIN`` and its own salt)."""
    return read_admission_and_judged(verdicts_path, worklist_path, plants_path,
                                     split, salt)[0]


def read_admission_and_judged(
    verdicts_path: Path = VERDICTS_PATH, worklist_path: Path = WORKLIST_PATH,
    plants_path: Path = PLANTS_PATH, split: str = EVAL, salt: str = SALT,
) -> tuple[dict, list[Judged]]:
    """:func:`read_admission` and the validated judged items it counted, so a caller can ask
    a question the admission's first-rejection buckets do not answer (naturalness, #379)."""
    items = read_items(plants_path, salt)
    sites = load_truth_sites(worklist_path)
    verdicts = read_verdicts(verdicts_path)
    judged = judged_items(items, sites, verdicts, split)
    return {
        "verdicts_sha256": hashlib.sha256(verdicts_path.read_bytes()).hexdigest(),
        **_admission(judged),
    }, judged


def unnatural_count(judged: Iterable[Judged]) -> int:
    """Answered items the owner heard as unnatural, whatever mark was heard.

    Orthogonal to admission: :meth:`Judged.rejection` reports ``unclear`` or ``wrong_mark``
    first, so an unnatural answer with either would vanish from its buckets."""
    return sum(item.answered and item.verdict.natural == UNNATURAL for item in judged)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--verdicts", type=Path, default=VERDICTS_PATH)
    parser.add_argument("--worklist", type=Path, default=WORKLIST_PATH)
    parser.add_argument("--plants", type=Path, default=PLANTS_PATH)
    parser.add_argument("--split", default=EVAL,
                        help="the manifest half to count (v1's eval; the #379 pilot's train)")
    parser.add_argument("--salt", default=SALT,
                        help="the work whose item ids and opaque file names the manifest uses")
    parser.add_argument("--out", type=Path, default=ADMISSION_PATH,
                        help="the admission record (default: the committed admission.json)")
    args = parser.parse_args()
    record = read_admission(args.verdicts, args.worklist, args.plants, args.split, args.salt)
    write_text_atomically(args.out, json.dumps(
        record, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    pairs = record["pairs"]
    print(f"Admitted {pairs['admitted']} of {pairs['heard']} heard eval pairs "
          f"({pairs['admission_rate']}); plants {record['plants']['admitted']}/"
          f"{record['plants']['heard']}, decoys {record['decoys']['admitted']}/"
          f"{record['decoys']['heard']}")


if __name__ == "__main__":
    main()
