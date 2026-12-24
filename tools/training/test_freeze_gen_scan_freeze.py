"""The scan's keeper-parent rule, its git-only item 4 and its pre-freeze scope (#409, round 2).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (architect r27 C2, C4 and §4; extends ``test_freeze_gen_scan.py``)
-------------------------------------------------------------------------------------------
``training.freeze_scan``:

* **C2.** A record that names an arm (``config_arm``) or a keeper checkpoint (a ``sha256`` in
  ``keeper_sha256``) among its ``parents`` is a hit whatever its ``kind``, except ``train``: a
  ``label`` record with a keeper parent (the shape ``substitution_sizing`` writes) is a hit. The
  confirm-role rule stays ``eval``-only.
* **Item 4, git only.** ``scan_committed_artifacts(repo, *, keeper_sha256=(), rev=None,
  slice_commit=SLICE_COMMIT)``: ``SLICE_COMMIT`` is the commit that cut the fresh slice
  (3e3a520b...). A commit after ``slice_commit`` (up to ``rev``, default HEAD) that touches
  ``tools/tadabur/tlog/fresh/confirm.1.jsonl`` or ``tools/tadabur/tlog/fresh/provenance.json`` makes
  that path a hit: a re-cut or an edit of the sealed manifest shows in git without reading a
  byte of it. A repository that does not contain ``slice_commit`` has nothing to compare and
  gives no such hit. The check never opens the manifest and never runs ``git status``, ``diff``,
  ``show``, ``cat-file`` or ``hash-object`` naming it.
* **``rev``.** With ``rev`` the scan reads the tracked files of that commit's tree (from git's
  objects), not the working tree.
* **C4.** ``scan_before_freeze(repo, *, keeper_sha256=(), slice_commit=SLICE_COMMIT)`` scans the
  tree at HEAD while ``docs/clean-tlog-freeze.json`` is not committed at HEAD, and the tree at the
  committed record's ``generator.git_commit`` once it is, so #410's arm decodes (committed after
  the freeze) are never a hit and an arm decode committed before it always is. A record whose
  ``generator.git_commit`` is not a commit of the repository raises ``ValueError``.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from training import freeze_scan

KEEPER = "9" * 64
FRESH = "tools/tadabur/tlog/fresh"
SEALED = f"{FRESH}/confirm.1.jsonl"
SLICE_PROVENANCE = f"{FRESH}/provenance.json"
FREEZE = "docs/clean-tlog-freeze.json"


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@e.x",
                           "-c", "commit.gpgsign=false", *args], check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "checkout"
    root.mkdir()
    _git(root, "init", "-q")
    return root


def _commit(root: Path, files: dict[str, object]) -> str:
    """Commit ``files`` (a dict is written as JSON, text as is) and return the new commit."""
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content if isinstance(content, str) else json.dumps(content),
                        encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "c")
    return _git(root, "rev-parse", "HEAD")


def _provenance(kind: str, roles=(), parents=()) -> dict:
    return {"kind": kind, "source": "tlog", "label_files": [], "parents": list(parents),
            "data_slices": [{"role": role, "rows": 1} for role in roles]}


def _paths(root: Path, **kwargs) -> list[str]:
    return [hit.path for hit in freeze_scan.scan_committed_artifacts(root, **kwargs)]


# --- C2: the keeper-parent rule is for every kind but train ------------------------------------


@pytest.mark.parametrize("parent", [{"config_arm": "labels_sukun"},
                                    {"name": "ckpt", "sha256": KEEPER}])
def test_a_label_record_with_an_arm_or_keeper_parent_is_a_hit(repo, parent):
    _commit(repo, {"x/provenance.json": _provenance("label", roles=["fresh.look"],
                                                      parents=[parent])})

    assert _paths(repo, keeper_sha256=(KEEPER,)) == ["x/provenance.json"]


@pytest.mark.parametrize("kind", ["label", "eval", "report"])
def test_the_keeper_parent_rule_does_not_depend_on_the_kind(repo, kind):
    _commit(repo, {"x/provenance.json": _provenance(kind, parents=[{"sha256": KEEPER}])})

    assert _paths(repo, keeper_sha256=(KEEPER,)) == ["x/provenance.json"]
    assert _paths(repo) == []                       # no keeper SHA given, no arm named


def test_a_train_record_with_a_keeper_parent_is_not_a_hit(repo):
    _commit(repo, {"x/provenance.json": _provenance(
        "train", parents=[{"sha256": KEEPER}, {"config_arm": "control"}])})

    assert _paths(repo, keeper_sha256=(KEEPER,)) == []


def test_the_confirm_role_rule_stays_for_decodes_only(repo):
    _commit(repo, {"a/provenance.json": _provenance("label", roles=["fresh.confirm.1"]),
                   "b/provenance.json": _provenance("eval", roles=["fresh.confirm.1"])})

    assert _paths(repo) == ["b/provenance.json"]


# --- item 4: the sealed manifest was not re-cut ------------------------------------------------


@pytest.fixture
def sliced(repo) -> tuple[Path, str]:
    """A checkout whose first commit is the slice: the sealed manifest and its provenance."""
    commit = _commit(repo, {SEALED: "sealed rows\n",
                            SLICE_PROVENANCE: _provenance("label", roles=["fresh.look"]),
                            "other.txt": "x\n"})
    return repo, commit


def test_a_checkout_whose_sealed_files_are_untouched_since_the_slice_has_no_hit(sliced):
    repo, slice_commit = sliced
    _commit(repo, {"other.txt": "changed\n", "docs/new.md": "x\n"})

    assert _paths(repo, slice_commit=slice_commit) == []


@pytest.mark.parametrize("path, content", [
    (SEALED, "re-cut rows\n"),
    (SLICE_PROVENANCE, _provenance("label", roles=["fresh.look", "fresh.confirm.1"])),
])
def test_a_later_commit_that_touches_a_sealed_path_is_a_hit_on_that_path(sliced, path, content):
    repo, slice_commit = sliced
    _commit(repo, {path: content})

    hits = freeze_scan.scan_committed_artifacts(repo, slice_commit=slice_commit)

    assert [hit.path for hit in hits] == [path]
    assert hits[0].reason.strip()


def test_touching_a_sealed_path_after_the_scanned_rev_is_not_seen(sliced):
    repo, slice_commit = sliced
    scanned = _commit(repo, {"other.txt": "later\n"})
    _commit(repo, {SEALED: "re-cut rows\n"})

    assert _paths(repo, slice_commit=slice_commit, rev=scanned) == []
    assert _paths(repo, slice_commit=slice_commit) == [SEALED]


def test_a_checkout_without_the_slice_commit_has_no_item_4_hit(repo):
    _commit(repo, {SEALED: "rows\n"})
    _commit(repo, {SEALED: "other rows\n"})

    assert _paths(repo) == []                      # the real slice commit is not in this repo


def test_item_4_never_opens_or_hashes_the_sealed_manifest(sliced, monkeypatch):
    repo, slice_commit = sliced
    _commit(repo, {SEALED: "re-cut rows\n"})
    forbidden = {"status", "diff", "show", "cat-file", "hash-object", "blame", "grep"}
    commands: list[list[str]] = []
    opened: list[str] = []

    class Spy(subprocess.Popen):
        def __init__(self, args, *a, **k):
            commands.append([str(part) for part in args] if not isinstance(args, str) else [args])
            super().__init__(args, *a, **k)

    real_open = open

    def guarded_open(file, *a, **k):
        if (isinstance(file, (str, bytes, os.PathLike))
                and os.fsdecode(file).endswith("confirm.1.jsonl")):
            opened.append(os.fsdecode(file))
        return real_open(file, *a, **k)

    monkeypatch.setattr(subprocess, "Popen", Spy)
    monkeypatch.setattr("builtins.open", guarded_open)

    assert _paths(repo, slice_commit=slice_commit) == [SEALED]
    assert opened == []
    assert commands, "the scan ran no git command"
    for command in commands:
        if any(part.endswith("confirm.1.jsonl") for part in command):
            assert not forbidden & set(command), command


# --- rev: the tracked files of a commit --------------------------------------------------------


def test_with_a_rev_the_scan_reads_that_commits_files_not_the_working_tree(repo):
    clean = _commit(repo, {"x/provenance.json": _provenance("eval", roles=["fresh.look"])})
    _commit(repo, {"x/provenance.json": _provenance("eval", roles=["fresh.confirm.1"])})
    (repo / "x" / "provenance.json").write_text(
        json.dumps(_provenance("eval", roles=["fresh.look"])), encoding="utf-8")

    assert _paths(repo, rev=clean) == []
    assert _paths(repo, rev="HEAD") == ["x/provenance.json"]


# --- C4: before the freeze, or at the freeze's generator commit -------------------------------


def _freeze_record(commit: str) -> dict:
    return {"schema": "clean-tlog-freeze/1", "generator": {
        "module": "training.clean_tlog_freeze", "git_commit": commit}}


def test_without_a_committed_freeze_the_head_tree_is_scanned(repo):
    _commit(repo, {"README.md": "x\n"})
    assert freeze_scan.scan_before_freeze(repo) == []

    _commit(repo, {"d/provenance.json": _provenance("eval", roles=["fresh.confirm.1"])})

    assert [hit.path for hit in freeze_scan.scan_before_freeze(repo)] == ["d/provenance.json"]


def test_after_the_freeze_the_tree_at_the_generator_commit_is_scanned(repo):
    generator = _commit(repo, {"README.md": "x\n"})
    _commit(repo, {FREEZE: _freeze_record(generator)})
    # #410's decodes of an arm, committed after the freeze, are legitimate.
    _commit(repo, {"arms/provenance.json": _provenance("eval", roles=["fresh.confirm.1"],
                                                      parents=[{"config_arm": "control"}]),
                   "arms/manifest.json": {"producer": {"identity": {"config_arm": "control"}}}})

    assert freeze_scan.scan_before_freeze(repo) == []


def test_an_arm_decode_committed_before_the_generator_commit_is_still_a_hit(repo):
    _commit(repo, {"early/manifest.json": {"producer": {"identity": {"config_arm": "control"}}}})
    generator = _commit(repo, {"README.md": "x\n"})
    _commit(repo, {FREEZE: _freeze_record(generator)})
    _commit(repo, {"late/manifest.json": {"producer": {"identity": {"config_arm": "control"}}}})

    assert [hit.path for hit in freeze_scan.scan_before_freeze(repo)] == ["early/manifest.json"]


def test_the_sealed_manifest_is_still_watched_up_to_the_generator_commit(sliced):
    repo, slice_commit = sliced
    _commit(repo, {SEALED: "re-cut rows\n"})
    generator = _commit(repo, {"README.md": "x\n"})
    _commit(repo, {FREEZE: _freeze_record(generator)})
    _commit(repo, {SEALED: "re-cut again\n"})

    hits = freeze_scan.scan_before_freeze(repo, slice_commit=slice_commit)

    assert [hit.path for hit in hits] == [SEALED]


def test_a_freeze_record_naming_no_commit_of_the_repository_is_refused(repo):
    _commit(repo, {FREEZE: _freeze_record("d" * 40)})

    with pytest.raises(ValueError, match="git_commit|commit"):
        freeze_scan.scan_before_freeze(repo)
