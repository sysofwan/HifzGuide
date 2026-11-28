"""The static lineage guard: no committed run config or label manifest names excluded lineage.

Fails naming file and line, like ``tools/test_no_quran_lab_material.py``. It scans only the
files the new scheme writes (``provenance*.json`` and ``run_config.json``, wherever they are
committed). Legacy ``meta*.json``, ``models.json`` and the committed measurement history name
C95, r2 and r3 on purpose and are out of scope (docs/adr/0014-*.md says why).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from training import lineage

REPO = Path(__file__).resolve().parents[2]


def is_manifest(path: str) -> bool:
    """A file the provenance scheme writes: ``run_config.json`` or ``provenance*.json``."""
    name = Path(path).name
    return name == "run_config.json" or (name.startswith("provenance") and name.endswith(".json"))


def tracked_manifests() -> list[str]:
    listing = subprocess.run(["git", "ls-files", "-z"], cwd=REPO, check=True,
                             capture_output=True).stdout
    paths = sorted(name.decode("utf-8") for name in listing.split(b"\0") if name)
    return [path for path in paths if is_manifest(path)]


def test_no_committed_run_config_or_provenance_manifest_names_excluded_lineage():
    found = [hit for path in tracked_manifests() if (REPO / path).is_file()
             for hit in lineage.scan_text(path, (REPO / path).read_text(encoding="utf-8"))]
    assert not found, ("excluded lineage in a committed manifest; see docs/adr/0014-*.md\n"
                       + "\n".join(found[:50]))


def test_the_scan_fails_a_run_config_that_names_a_forbidden_checkpoint(tmp_path):
    config = tmp_path / "run_config.json"
    config.write_text(
        '{\n "initialisation": {\n  "init_from": "/root/scratch/issue-252/runs/'
        'consonant3_candidate/checkpoint.pt"\n }\n}\n', encoding="utf-8")
    hits = lineage.scan_text(str(config), config.read_text(encoding="utf-8"))
    assert [hit.split(": ", 1)[0] for hit in hits] == [f"{config}:3"]


def test_the_scan_passes_a_run_config_that_names_h448_and_the_base(tmp_path):
    config = tmp_path / "run_config.json"
    config.write_text(
        '{\n "initialisation": {\n  "init_from": "/root/repos/HifzGuide/tools/runs/'
        'h448_stream/checkpoint.pt"\n },\n "teacher_revision": '
        '"01a1ef9fbe40d144ef845101e89ff924aed3fef5"\n}\n', encoding="utf-8")
    assert lineage.scan_text(str(config), config.read_text(encoding="utf-8")) == []
