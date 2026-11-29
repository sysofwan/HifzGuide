"""No Quran-Lab model, benchmark or output may be tracked (docs/adr/0013-no-quran-lab-comparisons.md).

The owner's rule: no HifzGuide model is evaluated, benchmarked, ranked or compared with
anything from Quran-Lab, because NPL-1.3 would make it a Quran-Lab Derivative. This guard
fails, naming file and line, when a tracked file mentions one of the banned names.
"""

from __future__ import annotations

import gzip
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

TERMS = (b"zipformer", b"quran-lab", b"quranlab", b"muno459", b"quranic-asr-benchmark",
         b"quran-tajweed-benchmark", b"tajweedformer", b"fastconformer-quran", b"sherpa")
BANNED = re.compile(b"|".join(map(re.escape, TERMS)), re.IGNORECASE)

NEWLINE = b"\n"

#: The files that state the rule and so must name what it bans.
ALLOWED = {
    "docs/adr/0013-no-quran-lab-comparisons.md",
    # frozen owner-approved doc whose only mention restates the ADR-0013 ban
    "docs/tlog-fresh-slices-amendment.md",
    "AGENTS.md",
    "tools/test_no_quran_lab_material.py",
}


def tracked_files() -> list[str]:
    listing = subprocess.run(["git", "ls-files", "-z"], cwd=REPO, check=True,
                             capture_output=True).stdout
    return sorted(name.decode("utf-8") for name in listing.split(b"\0") if name)


def line_hits(label: str, data: bytes) -> list[str]:
    # the corpus holds ~3 GB of gzip'd decodes: a lowered substring test is ~10x faster than
    # the case-insensitive regex, which then runs only on the files that hit
    lowered = data.lower()
    if not any(term in lowered for term in TERMS):
        return []
    return [f"{label}:{data.count(NEWLINE, 0, hit.start()) + 1}: {hit.group().decode('utf-8')}"
            for hit in BANNED.finditer(data)]


def scan(path: str, raw: bytes) -> list[str]:
    """Every banned name in a tracked file's path and bytes; a gzip is scanned raw and unpacked."""
    found = [f"{path}: path contains {hit.group().decode('utf-8')}"
             for hit in BANNED.finditer(path.encode("utf-8"))]
    found += line_hits(path, raw)
    if path.endswith(".gz"):
        found += line_hits(f"{path} (decompressed)", gzip.decompress(raw))
    return found


def mentions(path: str) -> list[str]:
    file = REPO / path
    if not file.is_file():  # a deletion not yet staged
        return []
    return scan(path, file.read_bytes())


def test_no_tracked_file_outside_the_allowlist_mentions_quran_lab():
    found = [line for path in tracked_files() if path not in ALLOWED for line in mentions(path)]
    assert not found, (f"{len(found)} Quran-Lab mention(s); see "
                       f"docs/adr/0013-no-quran-lab-comparisons.md\n" + "\n".join(found[:50]))


def test_the_guard_matches_every_banned_name_case_insensitively():
    for name in ("zipformer", "Quran-Lab", "quranlab", "Muno459", "quranic-asr-benchmark",
                 "quran-tajweed-benchmark", "TajweedFormer", "fastconformer-quran", "sherpa-onnx"):
        assert BANNED.search(f"x {name} y".encode()), name
    assert not BANNED.search(b"NVIDIA fastconformer, quran.db, qdat_bench")


def test_the_scan_catches_a_banned_path_and_a_banned_name_inside_a_gzip():
    packed = gzip.compress(b'{"model": "x"}\n{"model": "ZipFormer"}\n')
    assert BANNED.search(packed) is None  # invisible to a raw scan
    assert scan("data/decodes.jsonl.gz", packed) == [
        "data/decodes.jsonl.gz (decompressed):2: ZipFormer"]
    assert scan("tools/zipformer_run.py", b"") == [
        "tools/zipformer_run.py: path contains zipformer"]
    assert scan("tools/clean.py", b"nothing here\n") == []
