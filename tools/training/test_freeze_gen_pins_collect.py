"""Collecting the pins from the sizing record and the harness that graded it (#409, round 2).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (architect r27 B1 and M3)
-------------------------------------------------
``training.freeze_calc``:

* ``grader_database_sha256(provenance) -> str``: the ``sha256`` of the ``data_slices`` entry whose
  ``kind`` is ``"grader_database"`` in the committed ``substitution_sizing/provenance.json``: the
  bytes of the database file the harness opened when it graded the sizing (02fe3dd8...), not its
  ``grading_sha256`` and not ``harness.json``'s ``quran_db_sha256`` (the release asset's digest).
  No such entry raises ``ValueError`` naming ``grader_database``.
* ``collect_pins(sizing, provenance, *, harness_root, expected_binary_sha256=None) -> dict`` is
  ``pins_section`` with both digests found rather than typed:
  ``quran_db_sha256`` is ``grader_database_sha256(provenance)``; ``harness_binary_sha256`` is the
  SHA-256 of the binary of the harness at ``<harness_root>/<sizing pin_commit>/harness.json``
  (as ``muraja_policy.Harness.locate`` reads it, so the binary must print a build record naming
  that commit and the current protocol). It raises ``ValueError`` matching:
  "harness" when there is no such harness or its build record names another commit;
  "quran_db" when the database that harness opens does not hash to the provenance's digest;
  "harness_binary_sha256" when ``expected_binary_sha256`` (an optional cross-check) differs.

The tests use a fake harness directory: a shell script that prints the build record, and two small
files for the databases.
"""

from __future__ import annotations

import copy
import hashlib
import json
import stat
from pathlib import Path

import pytest

from training import freeze_calc
from training import freeze_fixtures as fixtures
from training import freeze_record, muraja_policy

REPO = Path(__file__).resolve().parents[2]
COMMIT = "b" * 40
DATABASE = b"the grader database bytes\n"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _script(commit: str = COMMIT) -> bytes:
    build = {"protocol_version": muraja_policy.HARNESS_PROTOCOL, "muraja_commit": commit,
             "scoring_keys": []}
    return f"#!/bin/sh\ncat > /dev/null\necho '{json.dumps(build)}'\n".encode()


def _harness(root: Path, *, build_commit: str = COMMIT, database: bytes = DATABASE) -> Path:
    directory = root / COMMIT
    directory.mkdir(parents=True)
    binary = directory / "muraja_harness"
    binary.write_bytes(_script(build_commit))
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    (directory / "quran.db").write_bytes(database)
    (directory / "layout.db").write_bytes(b"layout\n")
    (directory / "harness.json").write_text(json.dumps({
        "muraja_commit": COMMIT, "compiler": "swiftc", "binary": str(binary),
        "quran_db": str(directory / "quran.db"), "layout_db": str(directory / "layout.db"),
        "quran_db_sha256": "7" * 64}), encoding="utf-8")
    return root


@pytest.fixture
def harness_root(tmp_path) -> Path:
    return _harness(tmp_path / "harness")


@pytest.fixture(scope="module")
def sizing() -> dict:
    record = json.loads((REPO / "docs" / "substitution-sizing.json").read_text(encoding="utf-8"))
    return {**record, "pin_commit": COMMIT}


@pytest.fixture(scope="module")
def committed_provenance() -> dict:
    path = REPO / "tools" / "tadabur" / "substitution_sizing" / "provenance.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def provenance(committed_provenance) -> dict:
    """The committed record with its database digest replaced by the fake database's."""
    record = copy.deepcopy(committed_provenance)
    for entry in record["data_slices"]:
        if entry.get("kind") == "grader_database":
            entry["sha256"] = _sha(DATABASE)
    return record


def test_the_committed_provenance_gives_the_bytes_digest_of_the_grader_database(
        committed_provenance):
    assert freeze_calc.grader_database_sha256(committed_provenance) == (
        "02fe3dd80db1878b7027dd02dba86b42177ead660036362c69791e85994689ad")


def test_a_provenance_without_a_grader_database_entry_is_refused():
    with pytest.raises(ValueError, match="grader_database"):
        freeze_calc.grader_database_sha256({"data_slices": [{"role": "fresh.look", "rows": 1}]})


def test_the_pins_find_both_digests(sizing, provenance, harness_root):
    pins = freeze_calc.collect_pins(sizing, provenance, harness_root=harness_root)

    assert pins["harness_binary_sha256"] == _sha(_script())
    assert pins["quran_db_sha256"] == _sha(DATABASE)
    assert pins == freeze_calc.pins_section(
        sizing, harness_binary_sha256=_sha(_script()), quran_db_sha256=_sha(DATABASE))


def test_the_collected_pins_pass_the_schema(sizing, provenance, harness_root):
    record = fixtures.valid_record()
    record["pins"] = freeze_calc.collect_pins(sizing, provenance, harness_root=harness_root)

    assert freeze_record.validate(record) is None


def test_the_binary_digest_cross_check_must_match(sizing, provenance, harness_root):
    right = freeze_calc.collect_pins(sizing, provenance, harness_root=harness_root,
                                     expected_binary_sha256=_sha(_script()))
    assert right["harness_binary_sha256"] == _sha(_script())

    with pytest.raises(ValueError, match="harness_binary_sha256"):
        freeze_calc.collect_pins(sizing, provenance, harness_root=harness_root,
                                 expected_binary_sha256="0" * 64)


def test_a_missing_harness_is_refused(sizing, provenance, tmp_path):
    with pytest.raises(ValueError, match="harness"):
        freeze_calc.collect_pins(sizing, provenance, harness_root=tmp_path / "nothing")


def test_a_binary_whose_build_record_names_another_commit_is_refused(
        sizing, provenance, tmp_path):
    root = _harness(tmp_path / "harness", build_commit="c" * 40)

    with pytest.raises(ValueError, match="harness"):
        freeze_calc.collect_pins(sizing, provenance, harness_root=root)


def test_a_harness_built_for_another_commit_than_the_sizings_pin_is_refused(
        sizing, provenance, harness_root):
    other = {**sizing, "pin_commit": "d" * 40}

    with pytest.raises(ValueError, match="harness"):
        freeze_calc.collect_pins(other, provenance, harness_root=harness_root)


def test_a_database_the_harness_opens_that_is_not_the_recorded_one_is_refused(
        sizing, provenance, tmp_path):
    root = _harness(tmp_path / "harness", database=b"another database\n")

    with pytest.raises(ValueError, match="quran_db"):
        freeze_calc.collect_pins(sizing, provenance, harness_root=root)
