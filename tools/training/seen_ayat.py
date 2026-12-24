"""Derive the seen-ayat list for S3 from the #342 label set (#409, round 3).

An ayah is **seen** when a ``labelled`` record of the set carries at least one
*labelled sukun site* for it: a site whose case is ``mid_word``, ``waqf_final`` or
``wasl_final`` and whose outcome is ``labelled`` (principal r12 §2). The derivation
cross-checks its own count against the manifest's ``statistics.sites`` and binds the
list to the manifest's SHA-256, refusing a manifest or shard that does not match.

Usage (from ``tools/``):
    python -m training.seen_ayat \\
        --label-dir <dir holding labels.manifest.json and labels/> \\
        --out training/label_run/2026-12-07-full-r2/seen_ayat.json
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from tadabur.tlog_index import sha256_file, write_json
from training import freeze_calc, freeze_record, tlog_labels

SUKUN_CASES = ("mid_word", "waqf_final", "wasl_final")
_SIGNED = {dotted: value for dotted, value, _ in freeze_record.SIGNED_CONSTANTS}
_AYAH = re.compile(r"^(\d+):(\d+)$")


def _ayah_key(label: str) -> tuple[int, int]:
    match = _AYAH.fullmatch(label)
    if match is None:
        raise ValueError(f"a labelled record's assigned_label is not '<surah>:<ayah>': {label!r}")
    return int(match.group(1)), int(match.group(2))


def derive(label_dir, *, expected_manifest_sha256: str) -> dict:
    """The seen-ayat payload, refused unless the label set is the expected one."""
    label_dir = Path(label_dir)
    manifest_path = label_dir / tlog_labels.MANIFEST_NAME
    digest = sha256_file(manifest_path)
    if digest != expected_manifest_sha256:
        raise ValueError(
            f"the label-set manifest's digest is {digest}, not the expected "
            f"{expected_manifest_sha256}")
    manifest = tlog_labels.read_label_manifest(manifest_path)

    seen: set[tuple[int, int]] = set()
    sites = 0
    for record in tlog_labels.read_label_set(manifest_path):
        if record["status"] != "labelled":
            continue
        span = record["span"]
        if not isinstance(span, dict) or "assigned_label" not in span:
            raise ValueError(f"a labelled record has no span.assigned_label: {record['key']}")
        ayah = _ayah_key(span["assigned_label"])
        for word in record["words"]:
            for _, case, outcome in word["sites"]:
                if case in SUKUN_CASES and outcome == "labelled":
                    sites += 1
                    seen.add(ayah)

    expected_sites = freeze_calc.labelled_sukun_sites(manifest["statistics"])
    if sites != expected_sites:
        raise ValueError(
            f"the shards hold {sites} labelled sukun sites, but the manifest states "
            f"{expected_sites}")
    return {
        "label_set_manifest_sha256": digest,
        "ayat": [f"{surah}:{ayah}" for surah, ayah in sorted(seen)],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.seen_ayat")
    parser.add_argument("--label-dir", required=True,
                        help="directory holding labels.manifest.json and its shards")
    parser.add_argument("--out", required=True, help="path for the seen-ayat JSON")
    parser.add_argument("--expected-manifest-sha256",
                        help="defaults to the signed committed label-set manifest digest")
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    expected = (args.expected_manifest_sha256
                or _SIGNED["inputs.label_set_manifest.sha256"])
    payload = derive(args.label_dir, expected_manifest_sha256=expected)
    write_json(payload, Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
