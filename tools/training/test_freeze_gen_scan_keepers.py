"""Readiness and the write path scan with the keepers' digests (#409, reviewer r1 R1.2).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``clean_tlog_freeze.main``; ``freeze_scan``; architect r26 §8 item 2)
------------------------------------------------------------------------------------------------
A decode manifest, or a non-training provenance record, may identify an arm only by its
checkpoint's SHA-256. The scan finds that only when it is given the keeper digests, so both
command-line paths (``--check`` and the write path) read them from the committed completion
record of each arm's keeper, ``arm_log_<arm>`` in ``freeze_inputs.INPUT_SPECS`` (the file's
``checkpoint_sha256``, as ``keeper_export`` writes it), at the revision being scanned (HEAD, or the
freeze record's generator commit once one is committed), and pass them to the scan. A keeper log
that is missing, unreadable or without a digest is skipped: the scan still runs for every other
hit, and no checkpoint is ever opened.

The tests run ``main`` against a synthetic checkout with an empty input table (``specs=()``), so
only the scan can fail.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from training import clean_tlog_freeze
from training.freeze_inputs import INPUT_SPECS

KEEPER = "9" * 64
LOG = {spec.name: spec.path for spec in INPUT_SPECS}["arm_log_control"]
MANIFEST = "decodes/arm/manifest.json"
FREEZE = "docs/clean-tlog-freeze.json"
WRITE_FLAGS = ["--out-dir", "OUT", "--frozen-on", "2026-12-24", "--attest-no-arm-decoded",
               "--attest-confirm-1-sealed"]


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@e.x",
                           "-c", "commit.gpgsign=false", *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def _commit(root: Path, files: dict[str, object]) -> str:
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content if isinstance(content, str) else json.dumps(content),
                        encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "c")
    return _git(root, "rev-parse", "HEAD")


def _completion(digest: str = KEEPER) -> dict:
    return {"step": 15060, "checkpoint_sha256": digest, "tlog_rows": 1}


def _keeper_only_manifest() -> dict:
    # No config_arm: the manifest names the arm only by its checkpoint's digest.
    return {"producer": {"model": "x", "identity": {"checkpoint_sha256": KEEPER}}, "items": []}


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "checkout"
    root.mkdir()
    _git(root, "init", "-q")
    return root


def _check(repo: Path, capsys) -> tuple[int, str]:
    code = clean_tlog_freeze.main(["--check", "--repo", str(repo)], specs=())
    return code, capsys.readouterr().out


def _write(repo: Path, tmp_path: Path, capsys) -> str:
    argv = ["--repo", str(repo), *[str(tmp_path / "out") if a == "OUT" else a
                                   for a in WRITE_FLAGS]]
    with pytest.raises(SystemExit) as stop:
        clean_tlog_freeze.main(argv, specs=())
    capsys.readouterr()
    return str(stop.value.code)


def test_readiness_lists_a_decode_that_names_only_a_keepers_digest(repo, capsys):
    _commit(repo, {LOG: _completion(), MANIFEST: _keeper_only_manifest()})

    code, said = _check(repo, capsys)

    assert code == 1
    assert MANIFEST in said


def test_the_write_path_refuses_a_decode_that_names_only_a_keepers_digest(repo, tmp_path, capsys):
    _commit(repo, {LOG: _completion(), MANIFEST: _keeper_only_manifest()})

    said = _write(repo, tmp_path, capsys)

    assert MANIFEST in said
    assert not (tmp_path / "out").exists()


def test_without_the_keeper_log_the_same_manifest_is_not_a_hit(repo, capsys):
    _commit(repo, {MANIFEST: _keeper_only_manifest()})

    code, said = _check(repo, capsys)

    assert code == 0 and MANIFEST not in said


def test_a_log_of_another_digest_does_not_make_the_manifest_a_hit(repo, capsys):
    _commit(repo, {LOG: _completion("8" * 64), MANIFEST: _keeper_only_manifest()})

    assert _check(repo, capsys)[0] == 0


@pytest.mark.parametrize("log", ["not json {", {"step": 1}, {"checkpoint_sha256": 7}, [1, 2]])
def test_an_unreadable_keeper_log_is_skipped_and_the_other_hits_are_still_found(
        repo, capsys, log):
    _commit(repo, {LOG: log,
                   "decodes/other/manifest.json": {
                       "producer": {"identity": {"config_arm": "control"}}}})

    code, said = _check(repo, capsys)

    assert code == 1
    assert "decodes/other/manifest.json" in said


def test_a_keeper_digest_in_a_non_training_provenance_is_found_through_readiness(repo, capsys):
    _commit(repo, {LOG: _completion(), "x/provenance.json": {
        "kind": "label", "source": "tlog", "label_files": [], "data_slices": [],
        "parents": [{"name": "arm", "sha256": KEEPER}]}})

    code, said = _check(repo, capsys)

    assert code == 1 and "x/provenance.json" in said


def test_the_keepers_are_read_at_the_freeze_records_generator_commit(repo, capsys):
    generator = _commit(repo, {LOG: _completion(), MANIFEST: _keeper_only_manifest()})
    _commit(repo, {FREEZE: {"schema": "clean-tlog-freeze/1", "generator": {
        "module": "training.clean_tlog_freeze", "git_commit": generator}}})
    # #410's own decode of the arm, committed later, is legitimate and not scanned.
    _commit(repo, {"decodes/late/manifest.json": _keeper_only_manifest()})

    code, said = _check(repo, capsys)

    assert code == 1
    assert MANIFEST in said and "decodes/late/manifest.json" not in said


def test_a_keeper_log_committed_after_the_generator_commit_is_not_used(repo, capsys):
    generator = _commit(repo, {MANIFEST: _keeper_only_manifest()})
    _commit(repo, {FREEZE: {"schema": "clean-tlog-freeze/1", "generator": {
        "module": "training.clean_tlog_freeze", "git_commit": generator}}})
    _commit(repo, {LOG: _completion()})

    assert _check(repo, capsys)[0] == 0
