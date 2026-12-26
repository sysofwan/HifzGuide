"""The seven inputs #409 round 3 commits: the arm logs and the seen-ayat list.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (brief Acceptance criteria and Decisions)

* ``tools/training/arm_runs/<arm>/{completion,run_config,provenance}.json`` for ``control`` and
  ``labels_sukun`` are byte copies of the NAS keeper files (their SHA256SUMS digests are pinned
  below). No other file (no checkpoint) is committed there.
* ``tools/training/label_run/2026-12-07-full-r2/seen_ayat.json`` loads through
  ``freeze_calc.read_seen_ayat`` against the signed label-set manifest digest ``55e1d9fc...``.
* The freeze generator's readiness check reports none of these seven input names. It does not pin
  what else remains (the deliberate-take inputs land later).

These read committed files, so they pass only once the data is committed (readiness accepts
committed, clean files only).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from training import freeze_calc, freeze_inputs, freeze_record, lineage

REPO = Path(__file__).resolve().parents[2]
ARM_RUNS = REPO / "tools" / "training" / "arm_runs"
SEEN_AYAT = REPO / next(spec.path for spec in freeze_inputs.INPUT_SPECS
                        if spec.name == "label_set_seen_ayat")

#: sha256 of each keeper file, from the NAS SHA256SUMS (control, labels_sukun).
KEEPER_DIGESTS = {
    ("control", "completion.json"):
        "565e7aad88fb1cab0073b12078b57c90babd399794c6ad2ee794c790269ba4e7",
    ("control", "metrics.jsonl"):
        "719759eecbd69974a248c93e074aef0e50f1eb918d6609f470bfdb9f499a6ad7",
    ("control", "run_config.json"):
        "e3cc55a42bbc64faef3791a43bd77796f95e0b93f9ace99733d6d2731fe773b4",
    ("control", "provenance.json"):
        "e6668df6bdf449c42aa88f566514b9680471a076d80a80db34e7cb76a6d9ef70",
    ("labels_sukun", "completion.json"):
        "19ca9ce683de4d813a23cd8656b10698d0dd23bf145f17932ae8e30615339fe4",
    ("labels_sukun", "metrics.jsonl"):
        "70ded3e6dd7073d9808b8b0cb8c5d7b9fd9158d8ae3e212b8ce6e25483938a6a",
    ("labels_sukun", "run_config.json"):
        "472c25d3f6c0a430e7e8992c116313b7f9f40abba68f48a527fa5ac9fcc39701",
    ("labels_sukun", "provenance.json"):
        "ea578e299262ddad961e2a509c16f7ce0938de9ca4189f78382047276b758ac0",
}
CHECKPOINT_DIGESTS = {
    "control": "5d0ad77af7cfa70efa7a749ca73a1078575056a0f27f940be4dc8563a647c3b3",
    "labels_sukun": "26eb952fa671689ea665279bf577c6cf3ccb9ed00cf691b670a801e5a291173d",
}
THE_SEVEN = {
    "arm_log_control", "arm_log_labels_sukun",
    "keeper_run_config_control", "keeper_run_config_labels_sukun",
    "keeper_provenance_control", "keeper_provenance_labels_sukun",
    "label_set_seen_ayat",
}


@pytest.mark.parametrize(("arm", "name"), sorted(KEEPER_DIGESTS))
def test_each_arm_file_is_the_byte_copy_of_the_nas_keeper_file(arm, name):
    data = (ARM_RUNS / arm / name).read_bytes()

    assert hashlib.sha256(data).hexdigest() == KEEPER_DIGESTS[(arm, name)]


@pytest.mark.parametrize("arm", sorted(CHECKPOINT_DIGESTS))
def test_the_completion_names_the_keeper_checkpoint_and_holds_no_decode(arm):
    completion = json.loads((ARM_RUNS / arm / "completion.json").read_text(encoding="utf-8"))

    assert set(completion) == {"step", "checkpoint_sha256", "tlog_rows"}
    assert completion["checkpoint_sha256"] == CHECKPOINT_DIGESTS[arm]


@pytest.mark.parametrize("arm", sorted(CHECKPOINT_DIGESTS))
def test_only_the_evidence_files_are_committed_for_each_arm(arm):
    assert sorted(path.name for path in (ARM_RUNS / arm).iterdir()) == [
        "completion.json", "metrics.jsonl", "provenance.json", "run_config.json"]


@pytest.mark.parametrize("arm", sorted(CHECKPOINT_DIGESTS))
def test_the_committed_arm_manifests_name_no_excluded_lineage(arm):
    hits = [hit for name in ("provenance.json", "run_config.json")
            for hit in lineage.scan_text(name, (ARM_RUNS / arm / name).read_text(encoding="utf-8"))]

    assert hits == []


def _training_rows(arm):
    """(step, logged key names) for each training row; no values leave this helper."""
    rows = []
    path = ARM_RUNS / arm / "metrics.jsonl"
    for line_number, raw_line in enumerate(path.read_bytes().splitlines(), 1):
        try:
            line = raw_line.decode("utf-8")
            if not line.strip():
                continue
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            pytest.fail(f"{arm}: metrics.jsonl line {line_number} is not valid UTF-8 JSON",
                        pytrace=False)
        # distill_train marks eval records with split: val; every other row is a training row.
        if row.get("split") != "val":
            rows.append((row["step"], frozenset(row)))
    return rows


@pytest.mark.parametrize("arm", sorted(CHECKPOINT_DIGESTS))
def test_the_signed_lines_keys_are_logged_in_both_still_learning_windows(arm):
    # docs/clean-tlog-preregistration.md:350-351: the two 1,500-step windows that end
    # where the cooldown starts, steps S-6,000..S-4,500 and S-4,500..S-3,000, where S
    # is the run's registered steps. Half-open (start, end] so the shared endpoint
    # belongs to one window. Only key presence is checked; values are never read.
    steps = json.loads((ARM_RUNS / arm / "run_config.json").read_text(encoding="utf-8"))["steps"]
    training = _training_rows(arm)
    keys = frozenset(("kl_tlog", "haraka_agreement_tlog", "haraka_wrong_tlog",
                      "haraka_frames_tlog"))
    for end in (steps - 4_500, steps - 3_000):
        start = end - 1_500
        window = [(step, names) for step, names in training if start < step <= end]
        assert window, f"{arm}: no training row in steps {start}..{end}"
        missing = [
            {"step": step, "keys": sorted(keys - names)}
            for step, names in window if not keys <= names
        ]
        assert missing == [], f"{arm}: keys missing in steps {start}..{end}: {missing}"


def test_the_committed_seen_ayat_list_loads_against_the_signed_manifest_digest():
    signed = next(value for path, value, _ in freeze_record.SIGNED_CONSTANTS
                  if path == "inputs.label_set_manifest.sha256")
    assert signed.startswith("55e1d9fc")

    seen = freeze_calc.read_seen_ayat(SEEN_AYAT, label_set_manifest_sha256=signed)

    assert len(seen) == 4_981


def test_readiness_reports_none_of_the_seven_inputs_this_task_commits():
    problems = freeze_inputs.check_inputs(freeze_inputs.INPUT_SPECS, repo=REPO)

    assert THE_SEVEN.isdisjoint({problem.name for problem in problems})
