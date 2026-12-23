"""The look-mistake launcher's generated runner text, checked without contacting cuda-dev."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "issue-380-look-mistake.sh"
README = ROOT / "tools" / "tadabur" / "look_mistake" / "README.md"
SCRATCH = "/scratch/root"
REPO = f"{SCRATCH}/repo"
EXT = f"{REPO}/tools/tadabur/look_mistake/extension_1"


def _command(job: str, **env: str) -> str:
    overrides = {"ISSUE_ROOT": SCRATCH, **env}
    environment = {**os.environ, **overrides}
    for name in ("AUDIT", "PREVIOUS_WORKLIST", "PREVIOUS_SNIPS"):
        if name not in overrides:
            environment.pop(name, None)
    result = subprocess.run(["bash", str(SCRIPT), job, "print-command"],
                            capture_output=True, text=True, env=environment, check=True)
    return result.stdout


def test_default_prepare_points_at_the_frozen_pilot_in_the_staged_clone():
    text = _command("prepare")
    assert f"{REPO}/tools/tadabur/look_mistake/worklist.jsonl" in text
    assert f"{SCRATCH}/runs/word_times.jsonl.gz" in text
    assert "--previous-worklist" not in text and "--previous-snips" not in text


def test_repo_relative_extension_paths_resolve_against_the_staged_clone():
    text = _command(
        "prepare",
        AUDIT="tools/tadabur/look_mistake/extension_1",
        PREVIOUS_WORKLIST="tools/tadabur/look_mistake/worklist.jsonl",
    )
    assert f"--worklist '{EXT}/worklist.jsonl'" in text
    assert f"--previous-worklist '{REPO}/tools/tadabur/look_mistake/worklist.jsonl'" in text
    assert f"--previous-snips '{REPO}/tools/tadabur/look_mistake/snips.jsonl'" in text
    assert f"--word-times '{SCRATCH}/runs/word_times.new.jsonl.gz'" in text
    assert "--word-times '/scratch/root/runs/word_times.jsonl.gz'" not in text
    assert "/Users/" not in text and "$PWD" not in text


def test_extension_ui_serves_the_extended_draw_and_keeps_the_verdicts_path():
    text = _command("ui", AUDIT="tools/tadabur/look_mistake/extension_1")
    assert f"--worklist '{EXT}/worklist.jsonl'" in text
    assert f"--order '{EXT}/order.jsonl'" in text
    assert f"--verdicts '{SCRATCH}/verdicts.jsonl'" in text
    assert "/Users/" not in text


def test_readme_shell_examples_use_single_line_continuations():
    assert "\\\\" not in README.read_text(encoding="utf-8")


def test_readme_waits_for_prepare_check_before_launching_ui():
    text = README.read_text(encoding="utf-8")
    section = text.split("To prepare an extension block", 1)[1]
    assert "prepare check" in section and "exit 0" in section
    assert section.index("prepare launch") < section.index("prepare check") < section.index(
        "ui launch")
    assert "```bash\n" in section and section.count("```bash") >= 3
