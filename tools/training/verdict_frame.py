"""The fresh.confirm.1 frame list's row groups, pins and provenance digests (#348, PR 3b-i).

Amendment 3 C1 allows the decode code's six left-out reasons on the committed frame list, beside
the parent's own rule rows.  Every row of the frozen manifest is in exactly one group: graded (a
placement row graded by the grade files), rule (the frozen label names no ayah or a rule ayah;
the rule wins over whatever reason the list gives it), or listed (one of the six reasons).  The
label is always the frozen manifest's.  At most 2% of the manifest's gating rows may be listed;
rule rows never count.

Also defines the ``confirm_1_frame`` provenance slice an arm launcher writes and checks, and the
``pins`` check for the four confirm.1 decode manifests (amendment 3 C1).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from training import confirm_decode

#: The ``data_slices`` key an arm's confirm.1 decode provenance carries.
PROVENANCE_KEY = "confirm_1_frame"
#: The three digests that slice binds: the frame list and the two baseline manifests.
PROVENANCE_FIELDS = ("list_sha256", "base_manifest_sha256", "h448_manifest_sha256")

#: The six reasons amendment 3 C1 lets the committed frame list give a row.
LISTED_REASONS = (
    "straddles",
    "not_confirmed",
    "not_decoded",
    "unphraseable",
    "word_parity",
    "frames_short",
)

_PLACEMENT_FIELDS = frozenset({"key", "surah", "ayah", "start_word", "words", "gating"})
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Rule:
    """``ungradable.rule`` parsed by ``training.confirm_decode``."""

    named: frozenset[tuple[int, int]]
    entries: Mapping[tuple[int, int], str]
    no_ayah: bool

    @property
    def reasons(self) -> frozenset[str]:
        return frozenset(self.entries.values())


@dataclass(frozen=True)
class Groups:
    """The frame list's three groups over the frozen universe."""

    graded: frozenset[str]
    rule: frozenset[str]
    listed: Mapping[str, str]


def parse_rule(rule: Sequence[str]) -> Rule:
    """Parse the freeze's ``ungradable.rule`` with ``confirm_decode``'s parser."""
    entries = confirm_decode._rule_reasons(rule)
    return Rule(confirm_decode.named_ayat(rule), entries, "no_ayah" in rule)


def covers(rule: Rule, ayah) -> bool:
    """Whether the parent's rule leaves out a row with this frozen ``ayah`` label."""
    if ayah is None:
        return rule.no_ayah
    return ayah in rule.named


def reason_matches(rule: Rule, reason: str, ayah) -> bool:
    """Whether ``reason`` is the rule entry that covers the row's frozen ``ayah``."""
    if reason == "no_ayah":
        return rule.no_ayah and ayah is None
    return ayah is not None and rule.entries.get(ayah) == reason


def _refuse(message: str) -> None:
    raise ValueError(f"frame: {message}")


def groups(universe: Mapping[str, Mapping], rule: Sequence[str],
           frame_rows: Iterable[Mapping], graded: Iterable[str]) -> Groups:
    """Put every frozen confirm.1 row in exactly one group, or refuse naming ``frame``.

    ``universe`` is ``{key: {"ayah": (surah, ayah) | None, "gating": bool, ...}}``; ``frame_rows``
    the committed frame list (placements and ``{key, reason}`` rows); ``graded`` the keys the
    grade files grade.  The frozen label decides the rule group, never the list's reason.
    """
    parsed_rule = parse_rule(rule)
    graded = frozenset(graded)
    placements: set[str] = set()
    rule_keys: set[str] = set()
    listed: dict[str, str] = {}
    seen: set[str] = set()
    for row in frame_rows:
        if not isinstance(row, Mapping):
            _refuse("list row is malformed")
        key = row.get("key")
        if not isinstance(key, str):
            _refuse("list row has no string key")
        if key not in universe:
            _refuse(f"list names a key not in the frozen manifest: {key!r}")
        if key in seen:
            _refuse(f"list names {key!r} twice")
        seen.add(key)
        item = universe[key]
        ayah = item["ayah"]
        if set(row) == {"key", "reason"}:
            reason = row["reason"]
            if not isinstance(reason, str):
                _refuse(f"list reason for {key!r} is not a string")
            if reason in LISTED_REASONS:
                pass
            elif reason == "no_ayah":
                if not (parsed_rule.no_ayah and ayah is None):
                    _refuse(f"list reason 'no_ayah' does not cover {key!r}")
            elif reason in parsed_rule.reasons:
                if parsed_rule.entries.get(ayah) != reason:
                    _refuse(f"list reason {reason!r} does not cover {key!r}")
            else:
                _refuse(f"unknown list reason {reason!r} for {key!r}")
            if covers(parsed_rule, ayah):
                if key in graded:
                    _refuse(f"rule row {key!r} is graded")
                rule_keys.add(key)
            elif reason in LISTED_REASONS:
                if key in graded:
                    _refuse(f"listed row {key!r} is graded")
                listed[key] = reason
            else:
                _refuse(f"row {key!r} is in no group")
        elif set(row) == _PLACEMENT_FIELDS:
            if covers(parsed_rule, ayah):
                _refuse(f"rule row {key!r} is placed")
            if key not in graded:
                _refuse(f"placement row {key!r} is not graded")
            placements.add(key)
        else:
            _refuse(f"list row for {key!r} is malformed")
    missing = sorted(set(universe) - seen)
    if missing:
        _refuse(f"list omits frozen rows: {missing[:3]}")
    unplaced_graded = sorted(graded - placements)
    if unplaced_graded:
        _refuse(f"graded rows are not frame placements: {unplaced_graded[:3]}")
    gating_total = sum(1 for item in universe.values() if item["gating"])
    listed_gating = sum(1 for key in listed if universe[key]["gating"])
    if listed_gating * 50 > gating_total:
        _refuse(
            f"{listed_gating} gating rows are listed out, above 2% of the manifest's "
            f"{gating_total} gating rows"
        )
    return Groups(frozenset(placements), frozenset(rule_keys), listed)


def provenance_slice(list_sha256: str, base_manifest_sha256: str,
                     h448_manifest_sha256: str) -> dict:
    """The ``data_slices`` entry an arm launcher hands to ``lineage.write_provenance``."""
    return {PROVENANCE_KEY: {
        "list_sha256": list_sha256,
        "base_manifest_sha256": base_manifest_sha256,
        "h448_manifest_sha256": h448_manifest_sha256,
    }}


def arm_provenance_path(manifest_path: str) -> str:
    """An arm's confirm.1 decode provenance: ``provenance.<arm>.confirm_1.json`` beside its
    manifest (the lineage guard scans ``provenance*.json``)."""
    path = Path(manifest_path)
    name = path.name
    if name.endswith(".json.gz"):
        stem = name[:-len(".json.gz")]
    elif name.endswith(".json"):
        stem = name[:-len(".json")]
    else:
        stem = name
    return str(path.with_name(f"provenance.{stem}.json"))


def check_provenance(provenance, expected: Mapping[str, str], what: str) -> None:
    """Require exactly one well-formed ``confirm_1_frame`` slice equal to ``expected``."""
    if not isinstance(provenance, Mapping):
        raise ValueError(f"{what}: confirm_1_frame provenance is not an object")
    slices = provenance.get("data_slices")
    if not isinstance(slices, list):
        raise ValueError(f"{what}: provenance has no data_slices list for confirm_1_frame")
    found = [entry for entry in slices
             if isinstance(entry, Mapping) and PROVENANCE_KEY in entry]
    if len(found) != 1:
        raise ValueError(
            f"{what}: provenance holds {len(found)} confirm_1_frame data slices, not one")
    entry = found[0]
    if set(entry) != {PROVENANCE_KEY}:
        raise ValueError(
            f"{what}: confirm_1_frame slice carries other keys {sorted(entry)}")
    frame = entry[PROVENANCE_KEY]
    if not isinstance(frame, Mapping):
        raise ValueError(f"{what}: confirm_1_frame slice is not an object")
    if set(frame) != set(PROVENANCE_FIELDS):
        raise ValueError(
            f"{what}: confirm_1_frame fields {sorted(frame)} are not {list(PROVENANCE_FIELDS)}")
    for name in PROVENANCE_FIELDS:
        value = frame[name]
        if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
            raise ValueError(
                f"{what}: confirm_1_frame.{name} {value!r} is not a lower-case 64-digit "
                f"hex sha256")
        if value != expected[name]:
            raise ValueError(
                f"{what}: confirm_1_frame.{name} {value} is not the committed file's "
                f"{expected[name]}")


def check_pins(manifest, record: Mapping, what: str) -> None:
    """Require a confirm.1 manifest's ``pins`` to be the freeze record's two pins."""
    expected = {
        "muraja_commit": record["pins"]["muraja_commit"],
        "harness_binary_sha256": record["pins"]["harness_binary_sha256"],
    }
    pins = manifest.get("pins") if isinstance(manifest, Mapping) else None
    if not isinstance(pins, Mapping) or dict(pins) != expected:
        raise ValueError(
            f"{what}: confirm_1 manifest pins {pins!r} are not the freeze record's {expected!r}")
