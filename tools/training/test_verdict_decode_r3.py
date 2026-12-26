"""Sol r3 R3.1 and R3.2 regressions (#410): verified bytes and create-only publication.

* **R3.1.** ``freeze_guard._require_committed_document`` must return the bytes it compared to
  the committed blob, not a second working-file read, so a swap after the comparison cannot
  authorize a different identification tree.
* **R3.2.** A take-margins run stages and validates both outputs privately and publishes with
  create-only links, so a pair completed by another run after the initial absence check is
  preserved, never overwritten and never removed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from training import confirm_decode, freeze_guard
from training.test_verdict_decode_take_margins_frozen import Frozen

CONFIRM_1 = "fresh.confirm.1"


def _git(repo: Path, *arguments: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=t@example.com",
         "-c", "commit.gpgsign=false", *arguments],
        check=True, capture_output=True)


def _binding(tree: Path) -> str:
    return json.dumps({
        "kind": "label", "source": "tlog", "parents": [], "data_slices": [],
        "label_files": [{"path": str(tree.resolve()),
                         "sha256": hashlib.sha256(tree.read_bytes()).hexdigest()}],
    })


def test_r3_1_a_swap_after_the_comparison_read_cannot_authorize_another_tree(tmp_path,
                                                                            monkeypatch):
    repo = tmp_path / "repo"
    fresh = repo / "tools" / "tadabur" / "tlog" / "fresh"
    fresh.mkdir(parents=True)
    tree_a = tmp_path / "ident-a" / CONFIRM_1 / "clean.jsonl.gz"
    tree_b = tmp_path / "ident-b" / CONFIRM_1 / "clean.jsonl.gz"
    for tree, data in ((tree_a, b"window one"), (tree_b, b"window two")):
        tree.parent.mkdir(parents=True)
        tree.write_bytes(data)
    provenance = fresh / "provenance.json"
    provenance.write_text(_binding(tree_a), encoding="utf-8")
    _git(repo, "init", "--quiet")
    _git(repo, "add", "--", "tools/tadabur/tlog/fresh/provenance.json")
    _git(repo, "commit", "--quiet", "-m", "bind window one")
    alternate = _binding(tree_b)
    monkeypatch.setattr(freeze_guard, "REPO_ROOT", repo)
    read = Path.read_bytes
    swapped: list[bool] = []

    def swap_after_read(path: Path) -> bytes:
        data = read(path)
        if path == provenance and not swapped:
            swapped.append(True)
            provenance.write_text(alternate, encoding="utf-8")
        return data

    monkeypatch.setattr(Path, "read_bytes", swap_after_read)
    with pytest.raises(ValueError, match="does not bind"):
        confirm_decode._require_fresh_bindings(tree_b.parents[1], repo)
    assert swapped


def test_r3_2_a_completed_pair_appearing_during_scoring_is_preserved(tmp_path, monkeypatch):
    frozen = Frozen(tmp_path, monkeypatch, "h448")
    aliased = tmp_path / "scratch" / "c95.manifest.json.gz"
    aliased.parent.mkdir(parents=True)
    shutil.copyfile(frozen.world.manifest, aliased)
    other_artifact = b'{"wav_sha256": ["other"], "margins": [1.0]}\n'
    other_provenance = b'{"kind": "eval", "source": "other"}\n'

    class HookList(list):
        def append(self, value):
            if not frozen.out.exists():
                frozen.out.parent.mkdir(parents=True, exist_ok=True)
                frozen.out.write_bytes(other_artifact)
                frozen.provenance.write_bytes(other_provenance)
            super().append(value)

    frozen.scored = HookList()
    with pytest.raises((SystemExit, ValueError)):
        frozen.main(manifest=aliased)
    assert frozen.out.read_bytes() == other_artifact
    assert frozen.provenance.read_bytes() == other_provenance
