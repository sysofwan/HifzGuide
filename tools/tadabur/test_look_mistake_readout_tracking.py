"""The #381 outcome files are tracked by git, not merely present on disk."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TADABUR = ROOT / "tools" / "tadabur"
DIR = TADABUR / "look_mistake"
FILES = (
    DIR / "verdicts.jsonl",
    DIR / "power.json",
    DIR / "readout.json",
    DIR / "readout.md",
    TADABUR / "truth_sites" / "tlog_mistakes.jsonl",
)


@pytest.mark.parametrize("path", FILES)
def test_every_outcome_file_is_tracked(path: Path):
    relative = path.relative_to(ROOT).as_posix()
    result = subprocess.run(["git", "ls-files", "--error-unmatch", "--", relative],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, f"{relative} is not tracked by git: {result.stderr}"
