"""Sol r1 R1.1 and R1.5 through the real ``_confirm_inputs`` on a synthetic confirm.1 slice, locked.

The wiring tests of ``test_verdict_decode_confirm_main.py`` patch ``_confirm_inputs``; this file
does not. It writes a small ``fresh.confirm.1`` world in the shapes the real files have -- the
frozen manifest at the freeze's own path and digest, ``meta.json``, a ``provenance.json`` whose
``label_files`` mix the confirm.1 identification trees (absolute scratch paths) with the look and
confirm.2 trees and the manifests (the real ``tools/tadabur/tlog/fresh/provenance.json`` lists
all of them), the decode and identification trees, and a grader database and harness file --
and runs ``confirm_decode.main`` over it with only the freeze, the loader, the audio stream, the
phonetizer and ``muraja_policy.MurajaText`` patched.

* **R1.1.** The placements are read from the ``--quran-db`` bytes whose digest was checked, not
  from the repo's ``data/quran.db`` (other bytes here).
* **R1.5.** ``<fresh-dir>/provenance.json`` is required and must bind the confirm.1
  identification trees with matching digests: a missing file, an empty ``label_files``, entries
  for other roles only, or a wrong digest each refuse (nothing loaded or written). The
  provenance the run writes cites the checked identification and decode trees' digests.
* **R2.1.** The canonical ``<repo>/tools/tadabur/tlog/fresh/provenance.json`` must be committed
  and unmodified: an untracked file, an unstaged edit and a staged-only edit are each refused
  (nothing loaded or written) even when the edit is mutually consistent -- the identification
  tree's windows moved from words 1-2 to 2-3 and the working copy's binding updated to match.

Changes to the Sol r1 version of this file, each because R2.1 requires it: ``ConfirmWorld`` is
a git checkout (it ``git init``s the repo, commits ``fresh/`` and patches
``freeze_guard.REPO_ROOT``); its identification tree is built by ``identify`` so a test can
swap it; the faked ayah has three words, not two, so a 2-3 window is phraseable; the existing
tests are otherwise unchanged.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tadabur import listening_session, tlog_fresh, tlog_pool, waqf_segments
from tadabur import truth_panel_fixtures as fx
from tadabur.tlog_index import sha256_file
from training import confirm_decode, freeze_guard
from training import muraja_policy as mp
from training.test_verdict_decode_confirm import (
    FILES,
    OFFSETS,
    REFERENCE,
    Run,
    _clips,
    _stream,
)
from training.test_verdict_decode_confirm_main import _keyed, _write_tree

CONFIRM_1 = tlog_fresh.FRESH_ROLES[1]
FRESH = Path("tools") / "tadabur" / "tlog" / "fresh"
GRADER_DB = b"the grader's bundled database"
HARNESS = b"the pinned Mach-O"
FOREIGN = [{"path": "/root/scratch/issue-337-fresh/ident/fresh.look/clean.jsonl.gz",
            "sha256": "ab" * 32},
           {"path": "/root/scratch/issue-337-fresh/ident/fresh.confirm.2/clean.jsonl.gz",
            "sha256": "cd" * 32}]


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeText:
    """``MurajaText`` stand-in: records the database bytes each construction opened."""

    opened: list[tuple[Path, bytes]] = []

    def __init__(self, path):
        type(self).opened.append((Path(path), Path(path).read_bytes()))

    def phoneme_word(self, surah, ayah, printed):
        return printed


def _git(repo: Path, *arguments: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=t@example.com",
                    "-c", "commit.gpgsign=false", *arguments], check=True, capture_output=True)


class ConfirmWorld:
    """``label_files`` picks the fresh provenance's entries (``"missing"`` writes none);
    ``committed`` says whether that file is committed with the rest of ``fresh/``."""

    def __init__(self, tmp_path: Path, monkeypatch, *, label_files="bound", committed=True):
        self.run = Run(tmp_path, monkeypatch)
        run, repo = self.run, self.run.repo
        self.tmp_path, self.label_files = tmp_path, label_files
        total = 40
        clips = _clips(total)
        self.rows = [{**row, "audio_sha256": _digest(clip)}
                     for row, clip in zip(fx.look_rows(), clips)]
        rows = self.rows
        self.fresh = repo / FRESH
        fresh = self.fresh
        fresh.mkdir(parents=True)
        manifest = fresh / "confirm.1.jsonl"
        manifest.write_bytes("".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ).encode("utf-8"))
        self.manifest = manifest
        run.record["inputs"]["fresh_confirm_1_manifest"] = {
            "path": str(FRESH / "confirm.1.jsonl"), "sha256": sha256_file(manifest)}
        (fresh / "meta.json").write_text(json.dumps(
            {"roles": {CONFIRM_1: {"rows": total, "gating": total}}}), encoding="utf-8")

        decodes = fx.decodes()
        self.decodes_dir = _write_tree(tmp_path / "decodes", CONFIRM_1, [
            _keyed(row, spans=decodes[fx.key(row)]) for row in rows], decoded=True)
        self.decode_tree = self.decodes_dir / CONFIRM_1 / "clean.jsonl.gz"
        self.identify(tmp_path / "ident", words=(1, 2))
        self.write_fresh_provenance()
        _git(repo, "init", "--quiet")
        _git(repo, "add", "--", str(FRESH / "meta.json"), str(FRESH / "confirm.1.jsonl"))
        if committed and (fresh / "provenance.json").exists():
            _git(repo, "add", "--", str(FRESH / "provenance.json"))
        _git(repo, "commit", "--quiet", "-m", "the fresh slice")
        monkeypatch.setattr(freeze_guard, "REPO_ROOT", repo)

        self.grader = tmp_path / "grader"
        self.grader.mkdir()
        self.quran_db, self.harness = self.grader / "quran.db", self.grader / "harness"
        self.quran_db.write_bytes(GRADER_DB)
        self.harness.write_bytes(HARNESS)
        (repo / "data").mkdir()
        (repo / "data" / "quran.db").write_bytes(b"the repository's own database")
        run.record["pins"]["quran_db_sha256"] = _digest(GRADER_DB)
        run.record["pins"]["harness_binary_sha256"] = run.harness = _digest(HARNESS)

        self.loads: list = []
        FakeText.opened = []
        monkeypatch.setattr(freeze_guard, "_validated_freeze", lambda: run.record)
        monkeypatch.setattr(confirm_decode, "load_baselines",
                            lambda models: self.loads.append(tuple(models)) or run.decoders)
        monkeypatch.setattr(tlog_pool, "shard_rows", _stream(run.calls, total))
        monkeypatch.setattr(mp, "MurajaText", FakeText)
        monkeypatch.setattr(waqf_segments, "uthmani_words", lambda label: ["w1", "w2", "w3"])
        monkeypatch.setattr(waqf_segments, "hafs_segment_reference",
                            lambda: lambda words: (REFERENCE, list(OFFSETS)))
        monkeypatch.setattr(listening_session, "uthmani_tanween",
                            lambda: lambda label: [False] * 3)
        self.cache = tmp_path / "cache"

    @property
    def trees(self) -> list[Path]:
        return [self.ident_tree, self.decode_tree]

    def identify(self, directory: Path, *, words: tuple[int, int]) -> None:
        """Write the identification tree under ``directory`` with every window at ``words``."""
        self.ident_dir = _write_tree(directory, CONFIRM_1, [
            _keyed(row, assigned_label=row["assigned_label"], word_from=words[0],
                   word_to=words[1], straddles=False) for row in self.rows], decoded=False,
            data_slices=[{"path": str(self.decode_tree), "sha256": sha256_file(self.decode_tree)}])
        self.ident_tree = self.ident_dir / CONFIRM_1 / "clean.jsonl.gz"

    def write_fresh_provenance(self) -> None:
        """The working copy of ``fresh/provenance.json`` binding the current identification tree."""
        bound = {"path": str(self.ident_tree.resolve()), "sha256": sha256_file(self.ident_tree)}
        entries = {
            "bound": [bound, *FOREIGN],
            "empty": [],
            "foreign_only": FOREIGN,
            "wrong_digest": [{**bound, "sha256": "ef" * 32}, *FOREIGN],
        }.get(self.label_files)
        if entries is not None:
            (self.fresh / "provenance.json").write_text(json.dumps({
                "kind": "label", "source": "tlog", "parents": [], "data_slices": [],
                "label_files": [*entries, {"path": str(FRESH / "confirm.1.jsonl"),
                                           "sha256": sha256_file(self.manifest)}]}),
                encoding="utf-8")

    def main(self, command: str = "produce") -> int:
        arguments = [command, "--repo", str(self.run.repo), "--ident-dir", str(self.ident_dir),
                     "--decodes-dir", str(self.decodes_dir), "--quran-db", str(self.quran_db)]
        if command == "produce":
            arguments += ["--cache-dir", str(self.cache), "--harness-binary", str(self.harness)]
        return confirm_decode.main(arguments)


@pytest.fixture(autouse=True)
def fake_audio(monkeypatch):
    monkeypatch.setattr(tlog_pool, "default_audio",
                        lambda data: np.frombuffer(data, dtype=np.float32))


@pytest.fixture
def world(tmp_path, monkeypatch) -> ConfirmWorld:
    return ConfirmWorld(tmp_path, monkeypatch)


# --- R1.1 -----------------------------------------------------------------------------------------
def test_every_placement_is_read_from_the_verified_grader_database(world):
    world.main("produce")
    assert FakeText.opened
    repo_database = world.run.repo / "data" / "quran.db"
    for path, data in FakeText.opened:
        assert data == GRADER_DB
        assert path.resolve() != repo_database.resolve()
    assert world.run.written() == FILES


def test_the_provenance_records_the_database_that_was_read(world):
    world.main("produce")
    provenance = json.loads((world.run.out / "provenance.json").read_text(encoding="utf-8"))
    assert any(entry.get("quran_db_sha256") == _digest(GRADER_DB)
               for entry in provenance["data_slices"] if isinstance(entry, dict))


# --- R1.5 -----------------------------------------------------------------------------------------
def test_the_output_provenance_cites_the_checked_trees(world):
    world.main("produce")
    provenance = json.loads((world.run.out / "provenance.json").read_text(encoding="utf-8"))
    cited = {entry["sha256"] for entry in provenance["data_slices"]
             if isinstance(entry, dict) and "sha256" in entry}
    assert {sha256_file(tree) for tree in world.trees} <= cited


@pytest.mark.parametrize("label_files", ["empty", "foreign_only", "wrong_digest"])
@pytest.mark.parametrize("command", ["frame", "produce"])
def test_a_fresh_provenance_that_does_not_bind_the_confirm_trees_is_refused(
        tmp_path, monkeypatch, label_files, command):
    world = ConfirmWorld(tmp_path, monkeypatch, label_files=label_files)
    with pytest.raises(ValueError):
        world.main(command)
    assert world.loads == [] and world.run.written() == set()


@pytest.mark.parametrize("command", ["frame", "produce"])
def test_a_missing_fresh_provenance_is_refused(tmp_path, monkeypatch, command):
    world = ConfirmWorld(tmp_path, monkeypatch, label_files="missing")
    with pytest.raises((ValueError, OSError)):
        world.main(command)
    assert world.loads == [] and world.run.written() == set()


# --- R2.1 -----------------------------------------------------------------------------------------
def _retarget_windows(world: ConfirmWorld) -> None:
    """Move every identified window to words 2-3 and make the working-copy binding agree."""
    world.identify(world.tmp_path / "ident-2-3", words=(2, 3))
    world.write_fresh_provenance()


def _start_words(world: ConfirmWorld) -> set[int]:
    path = world.run.out / "confirm_1_frame.jsonl"
    return {entry["start_word"] for line in path.read_text(encoding="utf-8").splitlines()
            if "start_word" in (entry := json.loads(line))}


def test_a_binding_committed_with_its_trees_is_accepted(world):
    world.main("produce")
    assert _start_words(world) == {1}


def test_a_consistent_binding_committed_to_other_windows_authorizes_them(world):
    """Control for the refusals below: only the commit state tells them from this run."""
    _retarget_windows(world)
    _git(world.run.repo, "add", "--", str(FRESH / "provenance.json"))
    _git(world.run.repo, "commit", "--quiet", "-m", "rebind")
    world.main("produce")
    assert _start_words(world) == {2}


@pytest.mark.parametrize("state", ["unstaged_edit", "staged_edit"])
@pytest.mark.parametrize("command", ["frame", "produce"])
def test_an_uncommitted_edit_of_the_binding_is_refused_even_when_it_is_consistent(
        world, state, command):
    _retarget_windows(world)
    if state == "staged_edit":
        _git(world.run.repo, "add", "--", str(FRESH / "provenance.json"))
    with pytest.raises((ValueError, RuntimeError, SystemExit)):
        world.main(command)
    assert world.loads == [] and world.run.written() == set()


@pytest.mark.parametrize("command", ["frame", "produce"])
def test_an_untracked_binding_is_refused(tmp_path, monkeypatch, command):
    world = ConfirmWorld(tmp_path, monkeypatch, committed=False)
    assert (world.fresh / "provenance.json").is_file()
    with pytest.raises((ValueError, RuntimeError, SystemExit)):
        world.main(command)
    assert world.loads == [] and world.run.written() == set()
