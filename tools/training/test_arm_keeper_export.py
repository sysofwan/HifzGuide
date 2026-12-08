"""The keeper checkpoint's export to the NAS (PRD #333 S4, issue #346, architect r12 Q3), written
before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
``training/keeper_export.py`` (new, stdlib only; ``python -m training.keeper_export export
RUN_DIR --arm ARM [--nas-root ROOT]``). The keeper is the run's final-step ``checkpoint.pt``;
the run's ``checkpoint.step<N>.pt`` rolling snapshots are not part of it.

* ``NAS_CHECKPOINTS == Path("/Volumes/NetBackup/HifzGuide/checkpoints")``; the destination is
  ``<nas_root>/<arm>/`` with ``arm`` one of ``training.arm_run.ARM_NAMES`` (``SystemExit`` for
  anything else, so a name cannot walk out of the root). The root is a parameter: no test
  touches ``/Volumes``.
* ``export_keeper(run_dir, nas_root, arm) -> Path`` copies ``checkpoint.pt``,
  ``run_config.json`` and ``provenance.json`` (each required: ``SystemExit`` when one is
  missing) into the destination with a ``SHA256SUMS`` beside them (``sha256sum`` format,
  ``<hex>  <name>``, sorted by name), and returns the destination. It refuses first -- and
  copies nothing -- when the run's ``provenance.json`` names excluded lineage
  (``training.lineage.require_clean``). It leaves no temporary file behind, is idempotent for an
  identical keeper, and refuses (``SystemExit``) to overwrite a different keeper.
* ``verify_keeper(destination)`` re-hashes every file ``SHA256SUMS`` lists and raises
  ``SystemExit`` naming a file that is missing or whose digest differs.
* ``drop_snapshots(run_dir, destination)`` deletes the run's rolling snapshots, only after
  ``verify_keeper(destination)`` passes and the destination's ``checkpoint.pt`` is the run's own;
  otherwise it raises ``SystemExit`` and deletes nothing. ``checkpoint.pt`` is never deleted.
* ``main(argv)``'s ``export`` is export, verify, then drop.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from training import arm_run, keeper_export, lineage

KEEPER_FILES = (
    "checkpoint.pt",
    "completion.json",
    "frame_manifest.json",
    "metrics.jsonl",
    "provenance.json",
    "run_config.json",
    "tlog_consumed.jsonl.gz",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_dir(tmp_path, *, provenance=None, arm="control", steps=20_000,
             tlog_rows=1_000) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    checkpoint = run / "checkpoint.pt"
    checkpoint.write_bytes(b"final step weights" * 100)
    (run / "run_config.json").write_text(
        json.dumps({"arm": arm, "steps": steps}), encoding="utf-8")
    (run / "completion.json").write_text(
        json.dumps({"step": steps, "checkpoint_sha256": _sha(checkpoint),
                    "tlog_rows": tlog_rows}), encoding="utf-8")
    (run / "provenance.json").write_text(
        json.dumps(provenance or {"kind": "train", "parents": [
            {"name": "muaalem-base", "path": "obadx/muaalem-model-v3_2"}]}), encoding="utf-8")
    (run / "frame_manifest.json").write_text(json.dumps({"shards": []}), encoding="utf-8")
    (run / "metrics.jsonl").write_text(json.dumps({"step": steps, "total": 1.0}) + "\n",
                                       encoding="utf-8")
    with gzip.open(run / "tlog_consumed.jsonl.gz", "wt", encoding="utf-8") as handle:
        for row in range(min(tlog_rows, 3)):
            handle.write(json.dumps({"row": row}) + "\n")
    for step in (6, 8):
        (run / f"checkpoint.step{step:07d}.pt").write_bytes(f"snapshot {step}".encode())
    return run


def _export(tmp_path, arm="control") -> tuple[Path, Path]:
    run = _run_dir(tmp_path, arm=arm)
    return run, keeper_export.export_keeper(run, tmp_path / "nas", arm)


def test_the_default_destination_is_the_nas_checkpoint_layout():
    assert keeper_export.NAS_CHECKPOINTS == Path("/Volumes/NetBackup/HifzGuide/checkpoints")


@pytest.mark.parametrize("arm", arm_run.ARM_NAMES)
def test_the_keeper_lands_in_a_folder_named_for_its_arm(tmp_path, arm):
    run, destination = _export(tmp_path, arm)

    assert destination == tmp_path / "nas" / arm
    for name in KEEPER_FILES:
        assert (destination / name).read_bytes() == (run / name).read_bytes()


def test_a_run_cannot_be_filed_under_another_arms_folder(tmp_path):
    run = _run_dir(tmp_path, arm="control")

    with pytest.raises(SystemExit, match="labels_sukun"):
        keeper_export.export_keeper(run, tmp_path / "nas", "labels_sukun")

    assert not (tmp_path / "nas" / "labels_sukun").exists()
    assert sorted(path.name for path in run.glob("checkpoint.step*.pt")) == [
        "checkpoint.step0000006.pt", "checkpoint.step0000008.pt"]


def test_a_run_config_with_no_arm_cannot_be_filed(tmp_path):
    run = _run_dir(tmp_path)
    (run / "run_config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(SystemExit, match="arm"):
        keeper_export.export_keeper(run, tmp_path / "nas", "control")

    assert not (tmp_path / "nas").exists()


def test_a_run_that_never_completed_is_not_a_keeper(tmp_path):
    run = _run_dir(tmp_path, steps=20_000)
    (run / "completion.json").unlink()

    with pytest.raises(SystemExit, match="completion.json"):
        keeper_export.export_keeper(run, tmp_path / "nas", "control")

    assert not (tmp_path / "nas" / "control").exists()
    assert sorted(path.name for path in run.glob("checkpoint.step*.pt")) == [
        "checkpoint.step0000006.pt", "checkpoint.step0000008.pt"]


def test_a_completion_record_short_of_the_registered_step_is_refused(tmp_path):
    run = _run_dir(tmp_path, steps=20_000)
    (run / "completion.json").write_text(
        json.dumps({"step": 2_000, "checkpoint_sha256": _sha(run / "checkpoint.pt")}),
        encoding="utf-8")

    with pytest.raises(SystemExit, match="2000|2,000"):
        keeper_export.export_keeper(run, tmp_path / "nas", "control")

    assert not (tmp_path / "nas" / "control").exists()


def test_a_completion_record_for_other_checkpoint_bytes_is_refused(tmp_path):
    run = _run_dir(tmp_path, steps=20_000)
    (run / "checkpoint.pt").write_bytes(b"a later save replaced the weights")

    with pytest.raises(SystemExit, match="digest"):
        keeper_export.export_keeper(run, tmp_path / "nas", "control")

    assert not (tmp_path / "nas" / "control").exists()


def test_a_run_that_read_past_its_arms_walk_rows_is_not_a_keeper(tmp_path):
    run = _run_dir(tmp_path, tlog_rows=arm_run.LABELLED_WALK_ROWS + 1)
    (run / "completion.json").write_text(
        json.dumps({"step": 20_000,
                    "checkpoint_sha256": _sha(run / "checkpoint.pt"),
                    "tlog_rows": arm_run.LABELLED_WALK_ROWS + 1}), encoding="utf-8")

    with pytest.raises(SystemExit, match="walk_rows"):
        keeper_export.export_keeper(run, tmp_path / "nas", "control")

    assert not (tmp_path / "nas" / "control").exists()


def test_a_completion_that_does_not_record_its_rows_is_refused(tmp_path):
    run = _run_dir(tmp_path)
    (run / "completion.json").write_text(
        json.dumps({"step": 20_000,
                    "checkpoint_sha256": _sha(run / "checkpoint.pt")}), encoding="utf-8")

    with pytest.raises(SystemExit, match="consumed tlog rows"):
        keeper_export.export_keeper(run, tmp_path / "nas", "control")


def test_every_copied_file_has_its_digest_in_a_sha256sum_listing(tmp_path):
    _, destination = _export(tmp_path)

    lines = (destination / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert lines == [f"{_sha(destination / name)}  {name}" for name in KEEPER_FILES]


def test_the_rolling_snapshots_and_the_scratch_files_are_not_the_keeper(tmp_path):
    _, destination = _export(tmp_path)

    assert sorted(path.name for path in destination.iterdir()) == sorted(
        [*KEEPER_FILES, "SHA256SUMS"])


@pytest.mark.parametrize("arm", ["labels", "omit", "../escape", ""])
def test_an_arm_that_is_not_an_arm_cannot_name_a_destination(tmp_path, arm):
    run = _run_dir(tmp_path)

    with pytest.raises(SystemExit):
        keeper_export.export_keeper(run, tmp_path / "nas", arm)

    assert not (tmp_path / "nas").exists()
    assert not (tmp_path / "escape").exists()


@pytest.mark.parametrize("missing", KEEPER_FILES)
def test_a_run_without_a_keeper_file_exports_nothing(tmp_path, missing):
    run = _run_dir(tmp_path)
    (run / missing).unlink()

    with pytest.raises(SystemExit, match=missing):
        keeper_export.export_keeper(run, tmp_path / "nas", "control")

    assert not (tmp_path / "nas" / "control").exists()


def test_a_run_that_descends_from_excluded_lineage_is_not_backed_up(tmp_path):
    run = _run_dir(tmp_path, provenance={"kind": "train", "parents": [{"name": "c95"}]})

    with pytest.raises(SystemExit, match="excluded lineage"):
        keeper_export.export_keeper(run, tmp_path / "nas", "control")

    assert not (tmp_path / "nas" / "control").exists()
    assert lineage.FILENAME == "provenance.json"


def test_re_exporting_the_same_keeper_is_idempotent(tmp_path):
    run, destination = _export(tmp_path)
    before = {path.name: path.read_bytes() for path in destination.iterdir()}

    assert keeper_export.export_keeper(run, tmp_path / "nas", "control") == destination

    assert {path.name: path.read_bytes() for path in destination.iterdir()} == before


def test_a_different_keeper_does_not_overwrite_one_on_the_nas(tmp_path):
    run, destination = _export(tmp_path)
    (run / "checkpoint.pt").write_bytes(b"another run's weights")

    with pytest.raises(SystemExit, match="checkpoint.pt"):
        keeper_export.export_keeper(run, tmp_path / "nas", "control")

    assert (destination / "checkpoint.pt").read_bytes().startswith(b"final step weights")


# --- verify ------------------------------------------------------------------------------------


def test_a_good_copy_verifies(tmp_path):
    _, destination = _export(tmp_path)

    keeper_export.verify_keeper(destination)


def test_a_short_copy_is_refused_against_the_source_digest(tmp_path, monkeypatch):
    run = _run_dir(tmp_path)
    copy_atomic = keeper_export._copy_atomic

    def short_copy(source, destination):
        copy_atomic(source, destination)
        if Path(destination).name == "run_config.json":
            Path(destination).write_bytes(b"{}")

    monkeypatch.setattr(keeper_export, "_copy_atomic", short_copy)

    with pytest.raises(SystemExit, match="run_config.json"):
        keeper_export.export_keeper(run, tmp_path / "nas", "control")


def test_an_unreachable_nas_root_is_a_named_refusal(tmp_path):
    run = _run_dir(tmp_path)
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("", encoding="utf-8")

    with pytest.raises(SystemExit, match="NAS"):
        keeper_export.export_keeper(run, blocked / "checkpoints", "control")


@pytest.mark.parametrize("name", KEEPER_FILES)
def test_a_copy_that_differs_by_one_byte_names_the_file(tmp_path, name):
    _, destination = _export(tmp_path)
    path = destination / name
    data = bytearray(path.read_bytes())
    data[0] ^= 1
    path.write_bytes(bytes(data))

    with pytest.raises(SystemExit, match=name):
        keeper_export.verify_keeper(destination)


def test_a_copy_missing_a_listed_file_names_it(tmp_path):
    _, destination = _export(tmp_path)
    (destination / "run_config.json").unlink()

    with pytest.raises(SystemExit, match="run_config.json"):
        keeper_export.verify_keeper(destination)


def test_a_copy_with_no_listing_does_not_verify(tmp_path):
    _, destination = _export(tmp_path)
    (destination / "SHA256SUMS").unlink()

    with pytest.raises(SystemExit, match="SHA256SUMS"):
        keeper_export.verify_keeper(destination)


@pytest.mark.parametrize("omitted", KEEPER_FILES)
def test_a_listing_that_omits_a_keeper_file_does_not_verify(tmp_path, omitted):
    _, destination = _export(tmp_path)
    lines = (destination / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    kept = [line for line in lines if not line.endswith(f"  {omitted}")]
    (destination / "SHA256SUMS").write_text("\n".join(kept) + "\n", encoding="utf-8")

    with pytest.raises(SystemExit, match=omitted):
        keeper_export.verify_keeper(destination)


def test_an_empty_listing_does_not_verify(tmp_path):
    _, destination = _export(tmp_path)
    (destination / "SHA256SUMS").write_text("", encoding="utf-8")

    with pytest.raises(SystemExit, match="does not list"):
        keeper_export.verify_keeper(destination)


def test_a_listing_line_that_is_not_a_digest_does_not_verify(tmp_path):
    _, destination = _export(tmp_path)
    lines = (destination / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    lines[0] = "not-a-digest  checkpoint.pt"
    (destination / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="sha256sum"):
        keeper_export.verify_keeper(destination)


# --- the snapshots go only after the keeper is safe --------------------------------------------


def _snapshots(run: Path) -> list[str]:
    return sorted(path.name for path in run.glob("checkpoint.step*.pt"))


def test_the_snapshots_are_dropped_once_the_copy_verifies(tmp_path):
    run, destination = _export(tmp_path)
    assert len(_snapshots(run)) == 2

    keeper_export.drop_snapshots(run, destination)

    assert _snapshots(run) == []
    assert (run / "checkpoint.pt").is_file() and (run / "metrics.jsonl").is_file()


def test_the_snapshots_stay_when_the_copy_does_not_verify(tmp_path):
    run, destination = _export(tmp_path)
    (destination / "checkpoint.pt").write_bytes(b"truncated")

    with pytest.raises(SystemExit):
        keeper_export.drop_snapshots(run, destination)

    assert len(_snapshots(run)) == 2 and (run / "checkpoint.pt").is_file()


def test_the_snapshots_stay_when_the_listing_is_incomplete(tmp_path):
    run, destination = _export(tmp_path)
    (destination / "provenance.json").unlink()
    lines = (destination / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    kept = [line for line in lines if not line.endswith("  provenance.json")]
    (destination / "SHA256SUMS").write_text("\n".join(kept) + "\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="provenance.json"):
        keeper_export.drop_snapshots(run, destination)

    assert len(_snapshots(run)) == 2 and (run / "checkpoint.pt").is_file()


def test_the_snapshots_stay_when_the_verified_copy_is_not_this_runs_keeper(tmp_path):
    run, destination = _export(tmp_path)
    (run / "checkpoint.pt").write_bytes(b"a later checkpoint")

    with pytest.raises(SystemExit):
        keeper_export.drop_snapshots(run, destination)

    assert len(_snapshots(run)) == 2


def test_the_command_exports_verifies_and_drops(tmp_path):
    run = _run_dir(tmp_path, arm="labels_sukun")

    keeper_export.main(["export", str(run), "--arm", "labels_sukun",
                        "--nas-root", str(tmp_path / "nas")])

    destination = tmp_path / "nas" / "labels_sukun"
    keeper_export.verify_keeper(destination)
    assert _snapshots(run) == []
