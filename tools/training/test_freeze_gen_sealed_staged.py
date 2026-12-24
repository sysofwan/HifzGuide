"""A staged change to the sealed manifest is not "committed" (#409, reviewer r1 R1.3).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``freeze_inputs.check_inputs`` / ``load_inputs``)
---------------------------------------------------------------------------
``git ls-files --error-unmatch`` proves only that the index names the sealed manifest, not that
the index agrees with ``HEAD``. For an input ``recorded_in`` a committed provenance file, the
check also compares the stage-zero index entry (``git ls-files -s``) with the entry of the
committed tree (``git ls-tree HEAD``) and lists the input as ``uncommitted`` when they differ, when
the path is in the index but not in ``HEAD``, or when the index holds the path in conflict
(stages 1-3). Both reads are of git's objects, so the manifest's bytes are still never opened,
hashed or compared with a worktree status, which is why the locked ``test_freeze_gen_sealed.py``
(a touched mtime; a bytes edit in the worktree) keeps its meaning: an unstaged edit is invisible
and a staged one is not. ``load_inputs`` refuses a staged replacement with ``InputRefusal``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from training.freeze_inputs import INPUT_SPECS, InputRefusal, check_inputs, load_inputs

FRESH = "tools/tadabur/tlog/fresh"
MANIFEST = f"{FRESH}/confirm.1.jsonl"
PROVENANCE = f"{FRESH}/provenance.json"
RECORDED = "5" * 64
SPEC = next(spec for spec in INPUT_SPECS if spec.name == "fresh_confirm_1_manifest")


def _git(root: Path, *args: str, stdin: str | None = None) -> str:
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@e.x",
                           "-c", "commit.gpgsign=false", *args], check=True, capture_output=True,
                          text=True, input=stdin).stdout.strip()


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
    _write(root, MANIFEST, "sealed rows\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "slice")
    return root


def _kinds(repo: Path) -> list[tuple[str, str]]:
    return [(problem.name, problem.kind) for problem in check_inputs([SPEC], repo=repo)]


def test_a_committed_and_indexed_manifest_is_ready(repo):
    assert _kinds(repo) == []


def test_a_staged_replacement_of_the_manifest_is_uncommitted(repo):
    _write(repo, MANIFEST, "replacement rows\n")
    _git(repo, "add", MANIFEST)

    assert _kinds(repo) == [(SPEC.name, "uncommitted")]


def test_loading_refuses_a_staged_replacement(repo):
    _write(repo, MANIFEST, "replacement rows\n")
    _git(repo, "add", MANIFEST)

    with pytest.raises(InputRefusal, match=SPEC.name):
        load_inputs([SPEC], repo=repo)


def test_a_manifest_staged_for_the_first_time_is_uncommitted(repo):
    _git(repo, "rm", "-q", MANIFEST)
    _git(repo, "commit", "-qm", "the slice had no manifest")
    _write(repo, MANIFEST, "new rows\n")
    _git(repo, "add", MANIFEST)

    assert _kinds(repo) == [(SPEC.name, "uncommitted")]


def test_a_manifest_in_conflict_in_the_index_is_uncommitted(repo):
    blob = _git(repo, "rev-parse", f"HEAD:{MANIFEST}")
    other = _git(repo, "hash-object", "-w", "--stdin", stdin="another side\n")
    _git(repo, "update-index", "--index-info", stdin=(
        f"0 {'0' * 40}\t{MANIFEST}\n"
        f"100644 {blob} 1\t{MANIFEST}\n100644 {other} 2\t{MANIFEST}\n"
        f"100644 {blob} 3\t{MANIFEST}\n"))

    assert _kinds(repo) == [(SPEC.name, "uncommitted")]


def test_a_staged_deletion_of_the_manifest_is_uncommitted_or_missing(repo):
    _git(repo, "rm", "-q", "--cached", MANIFEST)

    assert _kinds(repo) in ([(SPEC.name, "uncommitted")], [(SPEC.name, "missing")])


def test_an_unstaged_edit_is_still_not_read(repo):
    _write(repo, MANIFEST, "edited in the worktree only\n")

    assert _kinds(repo) == []


def test_the_staged_check_reads_git_objects_only(repo, monkeypatch):
    commands: list[list[str]] = []

    class Spy(subprocess.Popen):
        def __init__(self, args, *a, **k):
            commands.append([args] if isinstance(args, str) else [str(part) for part in args])
            super().__init__(args, *a, **k)

    monkeypatch.setattr(subprocess, "Popen", Spy)
    assert _kinds(repo) == []

    on_manifest = [c for c in commands if any(part.endswith("confirm.1.jsonl") for part in c)]
    forbidden = {"status", "diff", "show", "cat-file", "hash-object", "blame", "grep"}
    assert any("ls-files" in c and ({"-s", "--stage"} & set(c)) for c in commands), (
        "the index was not read")
    assert any("ls-tree" in c or "rev-parse" in c for c in commands), (
        "the committed tree was not read")
    for command in on_manifest:
        assert not forbidden & set(command), command
