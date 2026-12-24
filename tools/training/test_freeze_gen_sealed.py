"""The sealed fresh.confirm.1 manifest is checked without git reading its bytes (#409, S1.2).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (selfcheck r1 S1.2; brief: "never opened or hashed")
----------------------------------------------------------------------------
``git status`` and ``git diff`` compare the working file with the index, and when the file's stat
data differ (a touched mtime is enough) git opens and hashes it. So for an input that is
``recorded_in`` a committed provenance file, ``check_inputs`` and ``load_inputs``:

* run no ``git status`` or ``git diff`` that names the input's path, or that names no path at all
  (a whole-tree status would hash it too); the tracked check is ``git ls-files --error-unmatch``,
  which reads the index only. This is watched at the subprocess boundary, since the locked
  ``open`` spy cannot see git's own reads;
* do not turn a benign change of the file's mtime into ``uncommitted``, and do not read an edit of
  its bytes (item 4 of the A5 scan finds a re-cut from the history instead);
* still list it as ``uncommitted`` when it is not tracked, and ``missing`` when absent;
* keep checking the provenance file that records the digest the strict way (committed and clean).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from training.freeze_inputs import INPUT_SPECS, check_inputs, load_inputs

FRESH = "tools/tadabur/tlog/fresh"
MANIFEST = f"{FRESH}/confirm.1.jsonl"
PROVENANCE = f"{FRESH}/provenance.json"
RECORDED = "5" * 64
SPEC = next(spec for spec in INPUT_SPECS if spec.name == "fresh_confirm_1_manifest")


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@e.x",
                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)


def _write(root: Path, relative: str, text: str) -> None:
    (root / relative).parent.mkdir(parents=True, exist_ok=True)
    (root / relative).write_text(text, encoding="utf-8")


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "checkout"
    root.mkdir()
    _git(root, "init", "-q")
    _write(root, PROVENANCE, json.dumps(
        {"kind": "label", "label_files": [{"path": MANIFEST, "sha256": RECORDED}]}))
    _write(root, MANIFEST, "stand-in rows\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "slice")
    return root


@pytest.fixture
def git_commands(monkeypatch) -> list[list[str]]:
    commands: list[list[str]] = []

    class Spy(subprocess.Popen):
        def __init__(self, args, *a, **k):
            commands.append([args] if isinstance(args, str) else [str(part) for part in args])
            super().__init__(args, *a, **k)

    monkeypatch.setattr(subprocess, "Popen", Spy)
    return commands


def _worktree_reads(commands: list[list[str]]) -> list[list[str]]:
    """Every git status or diff that could hash the manifest: it names it, or names no path."""
    found = []
    for command in commands:
        if "git" not in os.path.basename(command[0]) or not {"status", "diff"} & set(command):
            continue
        pathspec = command[command.index("--") + 1:] if "--" in command else []
        if not pathspec or any(path.endswith("confirm.1.jsonl") for path in pathspec):
            found.append(command)
    return found


def test_the_checker_of_git_commands_can_fail():
    assert _worktree_reads([["git", "-C", "r", "status", "--porcelain", "--", MANIFEST]])
    assert _worktree_reads([["git", "-C", "r", "diff"]])
    assert not _worktree_reads([["git", "-C", "r", "status", "--", PROVENANCE],
                                ["git", "-C", "r", "ls-files", "--error-unmatch", "--", MANIFEST]])


def test_checking_the_sealed_manifest_runs_no_git_status_or_diff_that_can_hash_it(
        repo, git_commands):
    assert check_inputs([SPEC], repo=repo) == []
    assert load_inputs([SPEC], repo=repo) == {SPEC.name: {"path": MANIFEST, "sha256": RECORDED}}

    assert git_commands, "the check ran no git command"
    assert _worktree_reads(git_commands) == []


def test_a_touched_manifest_is_neither_uncommitted_nor_hashed(repo, git_commands):
    later = (repo / MANIFEST).stat().st_mtime + 10_000
    os.utime(repo / MANIFEST, (later, later))

    assert check_inputs([SPEC], repo=repo) == []
    assert _worktree_reads(git_commands) == []


def test_an_edit_of_the_manifests_bytes_is_not_read(repo):
    _write(repo, MANIFEST, "edited rows\n")

    assert check_inputs([SPEC], repo=repo) == []


def test_an_untracked_manifest_is_still_uncommitted(repo):
    _git(repo, "rm", "-q", "--cached", MANIFEST)
    _git(repo, "commit", "-qm", "untrack")

    problems = check_inputs([SPEC], repo=repo)

    assert [(problem.name, problem.kind) for problem in problems] == [
        (SPEC.name, "uncommitted")]


def test_an_absent_manifest_is_still_missing(repo):
    _git(repo, "rm", "-q", MANIFEST)
    _git(repo, "commit", "-qm", "remove")

    assert [(p.name, p.kind) for p in check_inputs([SPEC], repo=repo)] == [(SPEC.name, "missing")]


def test_the_provenance_that_records_the_digest_is_still_checked_strictly(repo):
    _write(repo, PROVENANCE, json.dumps(
        {"kind": "label", "label_files": [{"path": MANIFEST, "sha256": "6" * 64}]}))

    assert [(p.name, p.kind) for p in check_inputs([SPEC], repo=repo)] == [
        (SPEC.name, "uncommitted")]
