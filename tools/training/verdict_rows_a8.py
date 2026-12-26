"""A8: Ship A's four lists and their model outcomes (#348, PR 3a)."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

from tadabur import exposure
from training import freeze_a8
from training import freeze_guard
from training.verdict_rows_common import MODELS, _frozen_path, _jsonl
from training.verdict_sites import SiteKey, Sites

A8_LISTS = (
    "letter_swap", "shaddah_not_prescribed", "mushaf_letter", "shaddah_as_prescribed",
)
A8_SELECTORS = ("h448_drawn", "base_only", "p35")
_SCALAR_INPUTS = (
    "ship_a_worklist", "listening_verdicts", "ship_a_sites",
    "ship_a_waqf_guard", "ship_a_onset_guard", "staged_audio_clips",
)


def _a8_selector(row) -> str:
    if row["source"] == "p35_fixture":
        return "p35"
    stratum = row["stratum"]
    if stratum.startswith("new_audit:") and stratum.endswith(":base_partner"):
        return "base_only"
    if stratum.startswith("ship_a") and ":h448_" in stratum:
        return "h448_drawn"
    raise ValueError(
        f"a8 worklist site {row['site_id']!r} has no a8 selector: "
        f"source={row['source']!r} stratum={stratum!r}"
    )


def _pinned_registry(record) -> exposure.ExposureRegistry:
    """The exposure registry the freeze record pins: every listed file digest-checked.

    Barred uses with no pinned file hold no exposures here; the real record pins every use.
    """
    entry = record["inputs"]["exposure_registry"]
    root = Path(freeze_guard.REPO_ROOT)
    for listed in entry["files"]:
        path = root / listed["path"]
        if not path.is_file():
            raise ValueError(f"exposure registry file {listed['path']} is missing")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != listed["sha256"]:
            raise ValueError(
                f"exposure registry file {listed['path']} sha256 {digest} does not match "
                f"the freeze record {listed['sha256']}"
            )
    registry = exposure.load_registry(root / entry["path"])
    absent = {
        use: () for use in exposure.UNSEEN_BARRED_USES
        if use not in registry.recordings and use not in registry.shard_uses
    }
    if not absent:
        return registry
    return dataclasses.replace(
        registry,
        recordings={**absent, **registry.recordings},
        shard_uses=dict(registry.shard_uses),
    )


def values(record, sites: Sites, load_input) -> tuple[dict | None, str | None]:
    for name in _SCALAR_INPUTS:
        load_input(name)  # digest-checked before the canonical readers open the files
    registry = _pinned_registry(record)
    paths = {name: _frozen_path(record, name) for name in _SCALAR_INPUTS}
    kept, members = freeze_a8.kept_and_members(
        worklist_path=paths["ship_a_worklist"],
        verdicts_path=paths["listening_verdicts"],
        waqf_guard_path=paths["ship_a_waqf_guard"],
        onset_guard_path=paths["ship_a_onset_guard"],
        staged_path=paths["staged_audio_clips"],
        registry=registry,
    )
    verdicts = freeze_a8.read_verdicts(paths["listening_verdicts"])
    heard = {site: verdict.heard for site, verdict in verdicts.items()}
    worklist = _jsonl(load_input("ship_a_worklist"))
    sites_input = _jsonl(load_input("ship_a_sites"))
    work = {row["site_id"]: row for row in worklist}

    record_lists = record["a8"]["lists"]
    if set(record_lists) != set(A8_LISTS):
        raise ValueError(
            f"a8 freeze record lists {sorted(record_lists)} are not {sorted(A8_LISTS)}"
        )
    for name, rows in members.items():
        ids = [row["site_id"] for row in rows]
        digest = freeze_a8.a8_digest(ids)
        clips = len({row["audio_filename"] for row in rows})
        expected = record_lists[name]
        if (digest != expected["sha256"] or len(ids) != expected["sites"]
                or clips != expected["clips"]):
            raise ValueError(
                f"a8 list {name} has {len(ids)} sites, {clips} clips and digest {digest}, "
                f"not the freeze record's {expected['sites']} sites, {expected['clips']} "
                f"clips and {expected['sha256']}"
            )

    selectors = {row["site_id"]: _a8_selector(row) for row in worklist}
    list_sites = {row["site_id"] for row in kept}

    ship = {}
    for model in MODELS:
        rows = sites.rows(SiteKey("ship_a", model, ""))
        ship[model] = {row["site_id"]: row for row in rows}
        missing = sorted(list_sites - set(ship[model]))
        if missing:
            raise ValueError(
                f"ship_a file for {model} is missing site(s) {missing[:5]}"
            )

    committed = {
        row["site_id"]: row["h448_committed"]
        for row in sites_input
        if row["site_id"] in list_sites
    }
    checked_ids = sorted(
        site for site in list_sites
        if site in committed and committed[site] is not None
    )
    expected_checked = record["a8"]["h448_check_sites"]
    if len(checked_ids) != expected_checked:
        raise ValueError(
            f"a8 h448_check_sites checked {len(checked_ids)} sites, not the freeze "
            f"record's {expected_checked}"
        )
    mismatches = sum(
        1 for site in checked_ids if ship["h448"][site]["committed"] != committed[site]
    )
    if mismatches:
        return None, (
            f"A8 is not reported: the h448 decode does not reproduce its committed result "
            f"on {mismatches} of {len(checked_ids)} checked sites"
        )

    checksum_bad = False
    for model in MODELS:
        for site, row in ship[model].items():
            source = work.get(site)
            if source is not None and row["clip_sha256"] != source["audio_sha256"]:
                checksum_bad = True
                break
        if checksum_bad:
            break
    if checksum_bad:
        return None, (
            "A8 is not reported: a ship_a clip cannot be restaged with its committed checksum"
        )

    def outcome_f(model, site):
        committed_mark = ship[model][site]["committed"]
        return committed_mark is not None and committed_mark != work[site]["prescribed"]

    def outcome_a(model, site):
        committed_mark = ship[model][site]["committed"]
        return committed_mark is not None and committed_mark == heard.get(site)

    def tally(sites_list, model):
        sites_list = list(sites_list)
        return {
            "sites": len(sites_list),
            "F": sum(1 for site in sites_list if outcome_f(model, site)),
            "A": sum(1 for site in sites_list if outcome_a(model, site)),
        }

    list_values = {}
    for name, rows in members.items():
        ids = [row["site_id"] for row in rows]
        models_stats = {}
        for model in MODELS:
            totals = tally(ids, model)
            models_stats[model] = {"F": totals["F"], "A": totals["A"]}
        discordant = {}
        for label, outcome in (("F", outcome_f), ("A", outcome_a)):
            control = {site for site in ids if outcome("control", site)}
            labels = {site for site in ids if outcome("labels_sukun", site)}
            discordant[label] = {
                "control_only": len(control - labels),
                "labels_sukun_only": len(labels - control),
            }
        list_values[name] = {
            "sites": len(ids),
            "models": models_stats,
            "discordant": discordant,
        }

    by_selector = {}
    for selector in A8_SELECTORS:
        selected = [
            row["site_id"] for row in worklist
            if row["site_id"] in list_sites and selectors[row["site_id"]] == selector
        ]
        by_selector[selector] = {
            model: tally(selected, model) for model in MODELS
        }
    early = [
        row["site_id"] for row in worklist
        if row["site_id"] in list_sites and row["shard"] < 20
    ]
    shards = {model: tally(early, model) for model in MODELS}

    return {
        "lists": list_values,
        "by_selector": by_selector,
        "shards_0_19": shards,
        "h448_check": {"checked": len(checked_ids), "mismatches": mismatches},
        "unchecked_sites": {
            "sites": sorted(list_sites - set(checked_ids)),
            "note": "h448 not checked against a committed result",
        },
    }, None
