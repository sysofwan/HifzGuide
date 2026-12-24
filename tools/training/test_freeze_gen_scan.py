"""The scan of committed artifacts for an arm decode (A5; architect r26 §8; #409, round 2).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
New module ``training.freeze_scan``:
``scan_committed_artifacts(repo, *, keeper_sha256=()) -> list[Hit]``, where a ``Hit`` has a
repo-relative POSIX ``path`` and a non-empty ``reason``, sorted by path. It reads only the files
**git tracks** in ``repo`` (a scratch file that is not committed is not evidence, which is why
the operator's attestation stays). A tracked JSON or ``.json.gz`` file is a hit when it is

* a decode manifest (a top-level ``producer`` with an ``identity``) whose identity names an arm
  (a ``config_arm`` key) or a checkpoint whose ``checkpoint_sha256`` is one of ``keeper_sha256``
  (r26 §8 item 2); or
* a provenance record of ``kind == "eval"`` (a decode) that does any of: reads a
  ``fresh.confirm.*`` slice in ``data_slices[].role`` (item 1), or names an arm or keeper
  checkpoint among its ``parents`` (``config_arm`` or a ``sha256`` in ``keeper_sha256``)
  (item 2).

Architect r26 §8 item 1 as written ("any provenance.json whose ``data_slices[].role`` names
``fresh.confirm.*``") would hit ``tools/tadabur/tlog/fresh/provenance.json`` and its ``ident/``
sibling: those are ``kind == "label"`` records of the slice's own construction and are committed
by design. So the confirm-role rule applies to decodes only (``kind == "eval"``), and a label
record is exempt from that rule alone: the arm or keeper parent rule applies to every record kind
except ``train`` (architect r27 C2; ``test_freeze_gen_scan_freeze.py`` pins a label record with a
keeper parent). A training record (``kind == "train"``, whose parents are h448 and base) trains a
new model and decodes no evaluation audio, so it never is a hit.

Items 3 and 4 of r26 §8 are not pinned: item 3 ("derived from a confirm manifest") has no
mechanical meaning, and ``meta.json`` carries no digest for item 4 (the confirm.1 digest is in
``provenance.json``'s ``label_files``; the confirm.1 manifest is never opened).

In readiness mode ``clean_tlog_freeze.main(["--check", "--repo", ...])`` prints each hit's path,
adds one to the problems that make it return 1, and a repo with none changes nothing.
"""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from training import clean_tlog_freeze, freeze_scan

REPO = Path(__file__).resolve().parents[2]
FRESH = "tools/tadabur/tlog/fresh"
DIAL = "tools/tadabur/confidence_dial"
KEEPER = "9" * 64
H448 = "eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a"


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@e.x",
                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "checkout"
    root.mkdir()
    _git(root, "init", "-q")
    return root


def _write(root: Path, relative: str, payload) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if relative.endswith(".gz"):
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            json.dump(payload, handle)
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")


def _commit(root: Path, relative: str, payload) -> None:
    _write(root, relative, payload)
    _git(root, "add", relative)
    _git(root, "commit", "-qm", f"add {relative}")


def _manifest(identity: dict) -> dict:
    return {"producer": {"model": "base", "model_ref": "x", "identity": identity}, "items": []}


def _provenance(kind: str, roles=(), parents=()) -> dict:
    return {"kind": kind, "source": "tlog", "label_files": [], "parents": list(parents),
            "data_slices": [{"role": role, "rows": 1} for role in roles]}


def _paths(root: Path, **kwargs) -> list[str]:
    return [hit.path for hit in freeze_scan.scan_committed_artifacts(root, **kwargs)]


# --- what is a hit ----------------------------------------------------------------------------


def test_an_empty_checkout_has_no_hits(repo):
    _commit(repo, "README.md", "x")  # not even JSON

    assert freeze_scan.scan_committed_artifacts(repo) == []


@pytest.mark.parametrize("relative", ["decodes/arm/manifest.json", "decodes/arm/manifest.json.gz"])
def test_a_decode_manifest_whose_identity_names_an_arm_is_a_hit(repo, relative):
    _commit(repo, relative, _manifest({"config_arm": "control", "checkpoint_sha256": KEEPER}))

    hits = freeze_scan.scan_committed_artifacts(repo)

    assert [hit.path for hit in hits] == [relative]
    assert hits[0].reason.strip()


def test_a_decode_manifest_of_a_keeper_checkpoint_is_a_hit_when_its_sha_is_given(repo):
    _commit(repo, "decodes/x/manifest.json.gz", _manifest({"checkpoint_sha256": KEEPER}))

    assert _paths(repo) == []
    assert _paths(repo, keeper_sha256=(KEEPER,)) == ["decodes/x/manifest.json.gz"]
    assert _paths(repo, keeper_sha256=("8" * 64,)) == []


def test_a_decode_manifest_of_a_baseline_is_not_a_hit(repo):
    _commit(repo, "decodes/base/manifest.json.gz",
            _manifest({"hub_revision": "01a1ef9fbe40d144ef845101e89ff924aed3fef5",
                       "model_ref": "obadx/muaalem-model-v3_2"}))
    _commit(repo, "decodes/h448/manifest.json.gz", _manifest({"checkpoint_sha256": H448}))

    assert _paths(repo, keeper_sha256=(KEEPER,)) == []


def test_a_decode_record_that_reads_a_confirm_slice_is_a_hit(repo):
    _commit(repo, "decodes/c/provenance.json", _provenance("eval", roles=["fresh.confirm.1"]))
    _commit(repo, "decodes/d/provenance.json",
            _provenance("eval", roles=["fresh.look", "fresh.confirm.2"]))

    assert _paths(repo) == ["decodes/c/provenance.json", "decodes/d/provenance.json"]


def test_a_decode_record_whose_parent_is_an_arm_or_keeper_is_a_hit(repo):
    _commit(repo, "decodes/a/provenance.json",
            _provenance("eval", roles=["fresh.look"], parents=[{"config_arm": "labels_sukun"}]))
    _commit(repo, "decodes/b/provenance.json",
            _provenance("eval", roles=["fresh.look"],
                        parents=[{"name": "ckpt", "sha256": KEEPER}]))

    assert _paths(repo) == ["decodes/a/provenance.json"]
    assert _paths(repo, keeper_sha256=(KEEPER,)) == ["decodes/a/provenance.json",
                                                     "decodes/b/provenance.json"]


def test_a_baseline_decode_of_the_look_slice_is_not_a_hit(repo):
    parents = [{"name": "muaalem-base", "hub_revision": "01a1ef9"},
               {"name": "h448", "sha256": H448}]
    _commit(repo, "decodes/base/provenance.json",
            _provenance("eval", roles=["fresh.look"], parents=parents))

    assert _paths(repo, keeper_sha256=(KEEPER,)) == []


def test_a_label_record_of_the_slice_itself_is_not_a_hit(repo):
    # The fresh slice's own provenance names the confirm roles by design.
    _commit(repo, f"{FRESH}/provenance.json",
            _provenance("label", roles=["fresh.look", "fresh.confirm.1", "fresh.confirm.2"]))
    _commit(repo, f"{FRESH}/ident/provenance.json",
            _provenance("label", roles=["fresh.confirm.1", "fresh.confirm.2"]))

    assert freeze_scan.scan_committed_artifacts(repo) == []


def test_a_training_record_that_names_the_baselines_is_not_a_hit(repo):
    parents = [{"name": "h448", "sha256": H448}, {"name": "muaalem-base"}]
    _commit(repo, "arm_timing/control/provenance.json",
            _provenance("train", roles=["tlog.train"], parents=parents))

    assert _paths(repo, keeper_sha256=(KEEPER,)) == []


def test_only_files_git_tracks_are_scanned(repo):
    _commit(repo, "tracked.txt", "x")
    _write(repo, "scratch/manifest.json", _manifest({"config_arm": "control"}))
    _write(repo, "scratch/provenance.json", _provenance("eval", roles=["fresh.confirm.1"]))

    assert freeze_scan.scan_committed_artifacts(repo) == []


def test_every_hit_is_listed_in_path_order(repo):
    _commit(repo, "z/manifest.json", _manifest({"config_arm": "control"}))
    _commit(repo, "a/provenance.json", _provenance("eval", roles=["fresh.confirm.1"]))

    hits = freeze_scan.scan_committed_artifacts(repo)

    assert [hit.path for hit in hits] == ["a/provenance.json", "z/manifest.json"]


def test_a_json_file_that_is_not_a_record_is_ignored(repo):
    _commit(repo, "data/list.json", [1, 2, 3])
    _commit(repo, "data/plain.json", {"kind": "eval"})
    _commit(repo, "data/producer.json", {"producer": "base"})

    assert freeze_scan.scan_committed_artifacts(repo) == []


# --- the committed data -----------------------------------------------------------------------


@pytest.fixture
def real_repo(repo) -> Path:
    """A checkout holding copies of the real fresh-slice and baseline-decode records."""
    for relative in (f"{FRESH}/provenance.json", f"{FRESH}/ident/provenance.json",
                     f"{FRESH}/meta.json", f"{DIAL}/base/provenance.json",
                     f"{DIAL}/h448/provenance.json", f"{DIAL}/base/manifest.json.gz",
                     f"{DIAL}/h448/manifest.json.gz",
                     "tools/training/arm_timing/2026-12-18/control/provenance.json"):
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / relative, target)
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "copy the real records")
    return repo


def test_the_fresh_slices_own_provenance_and_the_baseline_decodes_are_not_hits(real_repo):
    assert freeze_scan.scan_committed_artifacts(real_repo, keeper_sha256=(KEEPER,)) == []


def test_a_real_baseline_record_turned_into_an_arm_decode_is_a_hit(real_repo):
    relative = f"{DIAL}/base/provenance.json"
    record = json.loads((real_repo / relative).read_text(encoding="utf-8"))
    record["data_slices"].append({"role": "fresh.confirm.1", "rows": 19136})
    _write(real_repo, relative, record)
    _git(real_repo, "commit", "-qam", "decode confirm.1")

    assert _paths(real_repo) == [relative]


def test_the_committed_checkout_held_no_arm_decode_before_the_freeze():
    # Before a freeze is committed this scans HEAD; after it, the tree at the freeze record's
    # generator commit, so the guarantee stays checked once #410 commits arm decodes.
    assert freeze_scan.scan_before_freeze(REPO) == []


# --- readiness mode ---------------------------------------------------------------------------


def test_readiness_lists_each_hit_and_refuses(repo, capsys):
    _commit(repo, "decodes/arm/manifest.json", _manifest({"config_arm": "control"}))

    status = clean_tlog_freeze.main(["--check", "--repo", str(repo)], specs=())

    assert status == 1
    assert "decodes/arm/manifest.json" in capsys.readouterr().out


def test_readiness_without_a_hit_and_without_problem_inputs_is_ready(repo, capsys):
    _commit(repo, "README.md", "x")

    status = clean_tlog_freeze.main(["--check", "--repo", str(repo)], specs=())

    assert status == 0
    assert "ready" in capsys.readouterr().out
