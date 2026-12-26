"""Sol's review round 5, R5.1 (#348, PR 3a): ``reviewer-r5-findings.md``.

A commit adds the named path iff the path exists in its tree and in none of its parents' trees.
Merge commits count only when they themselves introduce the path; a path inherited from one
parent is not a new addition. These regressions build a small disposable repository and call
``verdict_readout._added_commit`` directly.
"""

from __future__ import annotations

import subprocess

import pytest

from training import freeze_guard
from training import verdict_readout

MANIFEST = "manifest.json"


def git(root, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.com",
         "-c", "commit.gpgsign=false", *args],
        check=True, capture_output=True, text=True,
    )
    return result.stdout.strip()


def init_repo(root) -> None:
    root.mkdir()
    git(root, "init", "-q")
    git(root, "symbolic-ref", "HEAD", "refs/heads/main")
    (root / "base.txt").write_text("base\n", encoding="utf-8")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "init")


def commit_file(root, name: str, content: str, message: str) -> str:
    (root / name).write_text(content, encoding="utf-8")
    git(root, "add", "-A")
    git(root, "commit", "-qm", message)
    return git(root, "rev-parse", "HEAD")


def test_a_merge_introduced_path_deleted_and_readded_is_refused(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    init_repo(root)
    monkeypatch.setattr(freeze_guard, "REPO_ROOT", root)
    git(root, "checkout", "-qb", "side")
    commit_file(root, "side.txt", "side\n", "side")
    git(root, "checkout", "-q", "main")
    commit_file(root, "main.txt", "main\n", "main")
    git(root, "merge", "--no-ff", "--no-commit", "-X", "ours", "side")
    commit_file(root, MANIFEST, "introduced by merge\n", "merge introduces manifest")
    git(root, "rm", "-q", MANIFEST)
    git(root, "commit", "-qm", "delete manifest")
    commit_file(root, MANIFEST, "readded\n", "re-add manifest")

    with pytest.raises(ValueError, match="added 2 times"):
        verdict_readout._added_commit(MANIFEST)


def test_a_path_added_once_on_a_branch_and_inherited_through_a_merge_is_returned(
        tmp_path, monkeypatch):
    root = tmp_path / "repo"
    init_repo(root)
    monkeypatch.setattr(freeze_guard, "REPO_ROOT", root)
    git(root, "checkout", "-qb", "side")
    added = commit_file(root, MANIFEST, "branch manifest\n", "side adds manifest")
    git(root, "checkout", "-q", "main")
    commit_file(root, "main.txt", "main\n", "main")
    git(root, "merge", "--no-ff", "-m", "merge side", "side")

    assert verdict_readout._added_commit(MANIFEST) == added


def test_two_branches_adding_the_path_are_refused(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    init_repo(root)
    monkeypatch.setattr(freeze_guard, "REPO_ROOT", root)
    git(root, "checkout", "-qb", "side")
    commit_file(root, MANIFEST, "side manifest\n", "side adds manifest")
    git(root, "checkout", "-q", "main")
    commit_file(root, MANIFEST, "main manifest\n", "main adds manifest")
    git(root, "merge", "--no-ff", "--no-commit", "-X", "ours", "side")
    git(root, "commit", "-qm", "merge keeping main manifest")

    with pytest.raises(ValueError, match="added 2 times"):
        verdict_readout._added_commit(MANIFEST)
