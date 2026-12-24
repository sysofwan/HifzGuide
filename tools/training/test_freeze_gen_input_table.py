"""The input table's round-2 additions and the keeper-evidence repoint (#409, r27 §3, §6).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``training.freeze_inputs.INPUT_SPECS``)
----------------------------------------------------------------
* ``substitution_sizing_provenance`` -- ``tools/tadabur/substitution_sizing/provenance.json``,
  where the pins' database digest is read (M3).
* ``quran_db`` -- ``data/quran.db``, the reference text the S3 extractor reads (M2, round 3).
* Each arm's keeper evidence is three committed byte copies of the keeper folder's files, at
  ``tools/training/arm_runs/<arm>/``: ``arm_log_<arm>`` is ``completion.json`` (it holds the step,
  the checkpoint SHA-256 and the consumed rows), and ``keeper_run_config_<arm>`` and
  ``keeper_provenance_<arm>`` are ``run_config.json`` and ``provenance.json``: the record's
  keeper entry carries all three digests. ``arm_log_<arm>`` no longer points at the arm file
  ``arm_file_<arm>`` points at; two unrelated names never share one config file.
* ``freeze_record.INPUT_NAMES`` stays covered, and the real table's names stay unique.
* Until the arms' evidence is committed, readiness lists these inputs as missing.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from training import freeze_record
from training.freeze_inputs import INPUT_SPECS, check_inputs

ARMS = ("control", "labels_sukun")
BY_NAME = {spec.name: spec for spec in INPUT_SPECS}


def test_the_sizing_provenance_and_the_quran_db_are_inputs():
    assert BY_NAME["substitution_sizing_provenance"].path == (
        "tools/tadabur/substitution_sizing/provenance.json")
    assert BY_NAME["quran_db"].path == "data/quran.db"
    assert not BY_NAME["quran_db"].directory


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("prefix, filename", [
    ("arm_log", "completion.json"), ("keeper_run_config", "run_config.json"),
    ("keeper_provenance", "provenance.json")])
def test_each_arms_keeper_evidence_is_a_committed_copy_under_arm_runs(arm, prefix, filename):
    spec = BY_NAME[f"{prefix}_{arm}"]

    assert spec.path == f"tools/training/arm_runs/{arm}/{filename}"
    assert not spec.directory and spec.recorded_in is None


@pytest.mark.parametrize("arm", ARMS)
def test_the_arm_log_is_no_longer_the_arm_file(arm):
    assert BY_NAME[f"arm_log_{arm}"].path != BY_NAME[f"arm_file_{arm}"].path
    assert BY_NAME[f"arm_file_{arm}"].path == f"tools/training/arms/{arm}.json"


def test_no_two_unrelated_inputs_share_a_file_except_the_documented_alias():
    paths: dict[str, list[str]] = {}
    for spec in INPUT_SPECS:
        paths.setdefault(spec.path, []).append(spec.name)

    shared = sorted(sorted(names) for names in paths.values() if len(names) > 1)

    assert shared == [["exclusion_verdicts", "listening_verdicts"]]


def test_the_table_still_covers_the_schema_and_its_names_are_unique():
    names = [spec.name for spec in INPUT_SPECS]

    assert len(names) == len(set(names))
    assert set(freeze_record.INPUT_NAMES) <= set(names)


def test_readiness_on_an_empty_checkout_lists_the_new_inputs(tmp_path):
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q"], check=True)

    missing = {problem.name for problem in check_inputs(INPUT_SPECS, repo=Path(tmp_path))}

    for arm in ARMS:
        assert {f"arm_log_{arm}", f"keeper_run_config_{arm}",
                f"keeper_provenance_{arm}"} <= missing
    assert {"substitution_sizing_provenance", "quran_db"} <= missing
