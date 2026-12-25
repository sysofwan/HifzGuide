"""Rebuild amendment 1 A8's four Ship A lists from the committed files (#409, round 1).

Amendment A8's procedure: start from the answered rows of ``ship_a/worklist.jsonl`` and the
owner's verdicts in ``listening_session/verdicts.jsonl``; remove the sites
``tadabur.exclusions.current()`` takes out, ``unclear`` verdicts, and the clips
``exposure.unseen_violations`` names. The four lists are each fixed by the SHA-256 of their
sorted site ids joined by newlines. The rebuild must reproduce A8's digests and counts.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from tadabur import exclusions, exposure, onset_guard, waqf_guard
from tadabur.listening_session import read_verdicts
from tadabur.staged_audio import load_staged_clips
from tadabur.tlog_index import read_jsonl
from tadabur.truth_sites import SHADDAH, UNCLEAR
from training import freeze_record

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKLIST = "tools/tadabur/ship_a/worklist.jsonl"
SITES = "tools/tadabur/ship_a/sites.jsonl"
WAQF_GUARD = "tools/tadabur/ship_a/waqf_guard.jsonl"
ONSET_GUARD = "tools/tadabur/ship_a/onset_guard.jsonl"
VERDICTS = "tools/tadabur/listening_session/verdicts.jsonl"
STAGED = "tools/tadabur/staged_audio/clips.jsonl"
EXPOSURE_DIR = "tools/tadabur/exposure"
LISTS = ("letter_swap", "shaddah_not_prescribed", "mushaf_letter", "shaddah_as_prescribed")


def a8_digest(site_ids) -> str:
    """SHA-256 of the sorted site ids joined by newlines, with no trailing newline (A8)."""
    return hashlib.sha256("\n".join(sorted(site_ids)).encode("utf-8")).hexdigest()


def _signed_a8(dotted: str):
    for path, value, _ in freeze_record.SIGNED_CONSTANTS:
        if path == dotted:
            return value
    raise KeyError(dotted)


def kept_and_members(
    *,
    worklist_path: Path,
    verdicts_path: Path,
    waqf_guard_path: Path,
    onset_guard_path: Path,
    staged_path: Path,
    registry: exposure.ExposureRegistry,
) -> tuple[list[dict], dict[str, list[dict]]]:
    """Amendment A8's kept worklist sites and their four lists.

    A worklist site is kept iff it has an owner verdict, is not excluded
    (``tadabur.exclusions``), its verdict is not ``unclear`` and its clip is not in
    ``exposure.unseen_violations`` of the staged clips and the registry.
    """
    verdicts = read_verdicts(verdicts_path)
    excluded = exclusions.Exclusions.of(
        waqf_realized=waqf_guard.realized_ids(
            guard_path=waqf_guard_path, verdicts_path=verdicts_path),
        onset_trimmed=onset_guard.trimmed_ids(
            guard_path=onset_guard_path, verdicts_path=verdicts_path),
        not_hafs=exclusions.not_hafs_ids(verdicts_path=verdicts_path),
    )
    staged = load_staged_clips(staged_path)
    unseen = exposure.unseen_violations(staged, registry)
    kept = [
        row for row in read_jsonl(worklist_path)
        if row["site_id"] in verdicts
        and row["site_id"] not in excluded
        and verdicts[row["site_id"]].heard != UNCLEAR
        and row["audio_filename"] not in unseen
    ]
    members: dict[str, list[dict]] = {name: [] for name in LISTS}
    for row in kept:
        heard = verdicts[row["site_id"]].heard
        if row["mark"] == SHADDAH:
            name = ("shaddah_as_prescribed" if heard == row["prescribed"]
                    else "shaddah_not_prescribed")
        else:
            name = "mushaf_letter" if heard == row["prescribed"] else "letter_swap"
        members[name].append(row)
    return kept, members


def a8_section(root=REPO_ROOT, *, verdicts_path=None) -> dict:
    """The record's ``a8`` section, rebuilt by amendment A8's own procedure."""
    root = Path(root)
    verdicts_file = Path(verdicts_path) if verdicts_path is not None else root / VERDICTS
    kept, members = kept_and_members(
        worklist_path=root / WORKLIST,
        verdicts_path=verdicts_file,
        waqf_guard_path=root / WAQF_GUARD,
        onset_guard_path=root / ONSET_GUARD,
        staged_path=root / STAGED,
        registry=exposure.load_registry(root / EXPOSURE_DIR),
    )
    sites = {row["site_id"]: row for row in read_jsonl(root / SITES)}

    lists: dict[str, dict] = {}
    for name in LISTS:
        rows = members[name]
        entry = {
            "sha256": a8_digest(row["site_id"] for row in rows),
            "sites": len(rows),
            "clips": len({row["audio_filename"] for row in rows}),
        }
        expected_digest = freeze_record.A8_DIGESTS[name]
        if entry["sha256"] != expected_digest:
            raise ValueError(
                f"A8 {name} digest is {entry['sha256']}, not the amendment's {expected_digest}")
        expected_sites = _signed_a8(f"a8.lists.{name}.sites")
        if entry["sites"] != expected_sites:
            raise ValueError(
                f"A8 {name} has {entry['sites']} sites, not the amendment's {expected_sites}")
        dotted_clips = f"a8.lists.{name}.clips"
        signed = [value for path, value, _ in freeze_record.SIGNED_CONSTANTS
                  if path == dotted_clips]
        if signed and entry["clips"] != signed[0]:
            raise ValueError(
                f"A8 {name} has {entry['clips']} clips, not the amendment's {signed[0]}")
        lists[name] = entry

    h448_check_sites = sum(
        1 for row in kept
        if row["site_id"] in sites and sites[row["site_id"]].get("h448_committed") is not None
    )
    if h448_check_sites != freeze_record.A8_H448_CHECK_SITES:
        raise ValueError(
            f"A8 has {h448_check_sites} h448 check sites, "
            f"not the amendment's {freeze_record.A8_H448_CHECK_SITES}")
    return {"lists": lists, "h448_check_sites": h448_check_sites}
