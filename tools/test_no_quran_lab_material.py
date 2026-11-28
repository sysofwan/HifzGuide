"""No Quran-Lab model, benchmark or output may be tracked (docs/adr/0013-no-quran-lab-comparisons.md).

The owner's rule: no HifzGuide model is evaluated, benchmarked, ranked or compared with
anything from Quran-Lab, because NPL-1.3 would make it a Quran-Lab Derivative. This guard
fails, naming file and line, when a tracked file mentions one of the banned names.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

BANNED = re.compile(
    rb"zipformer|quran-lab|quranlab|muno459|quranic-asr-benchmark|quran-tajweed-benchmark"
    rb"|tajweedformer|fastconformer-quran|sherpa",
    re.IGNORECASE,
)

NEWLINE = b"\n"

#: The files that state the rule and so must name what it bans.
ALLOWED = {
    "docs/adr/0013-no-quran-lab-comparisons.md",
    "AGENTS.md",
    "tools/test_no_quran_lab_material.py",
}


def tracked_files() -> list[str]:
    listing = subprocess.run(["git", "ls-files", "-z"], cwd=REPO, check=True,
                             capture_output=True).stdout
    return sorted(name.decode("utf-8") for name in listing.split(b"\0") if name)


def mentions(path: str) -> list[str]:
    """``path:line: term`` for each banned name in a file, read as bytes (gz and binary too)."""
    file = REPO / path
    if not file.is_file():  # a deletion not yet staged
        return []
    data = file.read_bytes()
    return [f"{path}:{data.count(NEWLINE, 0, hit.start()) + 1}: {hit.group().decode('utf-8')}"
            for hit in BANNED.finditer(data)]


def test_no_tracked_file_outside_the_allowlist_mentions_quran_lab():
    found = [line for path in tracked_files() if path not in ALLOWED for line in mentions(path)]
    assert not found, (f"{len(found)} Quran-Lab mention(s); see "
                       f"docs/adr/0013-no-quran-lab-comparisons.md\n" + "\n".join(found[:50]))


def test_the_guard_matches_every_banned_name_case_insensitively():
    for name in ("zipformer", "Quran-Lab", "quranlab", "Muno459", "quranic-asr-benchmark",
                 "quran-tajweed-benchmark", "TajweedFormer", "fastconformer-quran", "sherpa-onnx"):
        assert BANNED.search(f"x {name} y".encode()), name
    assert not BANNED.search(b"NVIDIA fastconformer, quran.db, qdat_bench")
