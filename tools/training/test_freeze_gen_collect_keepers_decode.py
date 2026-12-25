"""The keepers and decode sections (#409 round 3; architect r28 §3, r27 §6).

Contract this file pins (``training.freeze_calc``)
--------------------------------------------------
* ``keeper_entry(arm, *, completion, run_config, arm_file, digests) -> dict``: one keeper of the
  record. ``completion`` is the parsed keeper ``completion.json`` (``step``, ``checkpoint_sha256``),
  ``run_config`` the parsed ``run_config.json`` (``arm``, ``ema_decay``), ``arm_file`` the parsed
  committed ``training/arms/<arm>.json`` (``steps``), and ``digests`` the SHA-256 of the three
  evidence files: ``{"completion", "run_config", "provenance"}``. The entry's ``sha256`` and
  ``step`` come from ``completion``, ``config_arm`` and ``ema_decay`` from ``run_config``,
  ``registered_steps`` from the arm file, ``weights`` is ``"ema"`` (prereg §2) and the three
  ``*_sha256`` fields are ``digests``. Nothing is a typed value. It refuses (``ValueError`` naming the
  field) a completion whose step is not the arm file's ``steps`` (an interrupted run's last save),
  a run config that names another arm, and a checkpoint digest that is not 64 lowercase hex.
* ``decode_section(fingerprints) -> dict``: ``fingerprints`` is
  ``{set: {"base": checks, "h448": checks}}`` for ``fresh_look``, ``qdat`` and
  ``deliberate_takes``, each ``checks`` the ``producer.fingerprints.checks`` object
  (``mode, weights_dtype, batch_size, device_type, autocast, policy, model``). The section is
  ``{set: the five schema fields}``. It refuses, naming the set, when base and h448 differ in any
  of the five fields **or ``policy``** (``model`` differs by design and is ignored), and when
  ``deliberate_takes`` differs from ``fresh_look`` the same way. A missing set refuses.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from training import freeze_calc
from training import freeze_fixtures as fixtures
from training import freeze_record

REPO = Path(__file__).resolve().parents[2]
SHA = "c" * 64
DIGESTS = {"completion": "1" * 64, "run_config": "2" * 64, "provenance": "3" * 64}
FIELDS = ("mode", "weights_dtype", "batch_size", "device_type", "autocast")


def _entry(arm="control", **edits):
    arguments = {
        "completion": {"step": 777, "checkpoint_sha256": SHA, "tlog_rows": 10},
        "run_config": {"arm": arm, "ema_decay": 0.999, "steps": 777},
        "arm_file": {"arm": arm, "steps": 777, "ema_decay": 0.999},
        "digests": DIGESTS,
        **edits,
    }
    return freeze_calc.keeper_entry(arm, **arguments)


def test_a_keepers_sha_and_step_come_from_its_completion_not_from_a_typed_value():
    entry = _entry()

    assert entry["sha256"] == SHA
    assert entry["step"] == 777 == entry["registered_steps"]


def test_the_arm_ema_and_weights_come_from_the_run_config_and_the_signed_rule():
    entry = _entry("labels_sukun")

    assert (entry["config_arm"], entry["ema_decay"], entry["weights"]) == (
        "labels_sukun", 0.999, "ema")


def test_the_three_evidence_digests_are_the_loaded_ones():
    entry = _entry()

    assert (entry["completion_sha256"], entry["run_config_sha256"],
            entry["provenance_sha256"]) == ("1" * 64, "2" * 64, "3" * 64)


def test_a_different_completion_gives_a_different_entry():
    other = _entry(completion={"step": 777, "checkpoint_sha256": "d" * 64, "tlog_rows": 1})

    assert other["sha256"] == "d" * 64 != _entry()["sha256"]


def test_a_keeper_entry_with_the_committed_arm_files_passes_the_schema():
    steps = {arm: json.loads((REPO / f"tools/training/arms/{arm}.json").read_text())
             for arm in ("control", "labels_sukun")}
    record = fixtures.valid_record(control_sha256=SHA, labels_sukun_sha256="d" * 64)
    for arm, sha in (("control", SHA), ("labels_sukun", "d" * 64)):
        record["keepers"][arm] = freeze_calc.keeper_entry(
            arm,
            completion={"step": steps[arm]["steps"], "checkpoint_sha256": sha, "tlog_rows": 1},
            run_config={"arm": arm, "ema_decay": steps[arm]["ema_decay"]},
            arm_file=steps[arm], digests=DIGESTS)

    assert freeze_record.validate(record) is None


def test_a_step_other_than_the_arms_registered_steps_is_refused():
    with pytest.raises(ValueError, match="step"):
        _entry(completion={"step": 776, "checkpoint_sha256": SHA, "tlog_rows": 10})


def test_a_run_config_naming_another_arm_is_refused():
    with pytest.raises(ValueError, match="arm"):
        freeze_calc.keeper_entry(
            "control",
            completion={"step": 777, "checkpoint_sha256": SHA, "tlog_rows": 10},
            run_config={"arm": "labels_sukun", "ema_decay": 0.999},
            arm_file={"arm": "control", "steps": 777, "ema_decay": 0.999}, digests=DIGESTS)


@pytest.mark.parametrize("digest", ["", "C" * 64, "c" * 63, None])
def test_a_checkpoint_digest_that_is_not_lowercase_hex_is_refused(digest):
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        _entry(completion={"step": 777, "checkpoint_sha256": digest, "tlog_rows": 10})


# --- decode ----------------------------------------------------------------------------------


def _checks(model: str, **edits) -> dict:
    return {"mode": "muraja-app-checks-v2", "weights_dtype": "bf16", "batch_size": 1,
            "device_type": "cuda", "autocast": True, "policy": "fp32-features-v1",
            "model": model, **edits}


def _fingerprints() -> dict:
    return {name: {"base": _checks("obadx/muaalem-model-v3_2"), "h448": _checks("/runs/h448.pt")}
            for name in ("fresh_look", "qdat", "deliberate_takes")}


def test_equal_fingerprints_give_the_five_schema_fields_per_set():
    section = freeze_calc.decode_section(_fingerprints())

    assert section == {name: {"mode": "muraja-app-checks-v2", "weights_dtype": "bf16",
                              "batch_size": 1, "device_type": "cuda", "autocast": True}
                       for name in ("fresh_look", "qdat", "deliberate_takes")}


def test_the_section_passes_the_schema():
    record = fixtures.valid_record()
    record["decode"] = freeze_calc.decode_section(_fingerprints())

    assert freeze_record.validate(record) is None


@pytest.mark.parametrize("name", ["fresh_look", "qdat", "deliberate_takes"])
@pytest.mark.parametrize("field", [*FIELDS, "policy"])
def test_base_and_h448_differing_in_any_compared_field_refuse_naming_the_set(name, field):
    fingerprints = _fingerprints()
    value = fingerprints[name]["h448"][field]
    fingerprints[name]["h448"][field] = (not value if isinstance(value, bool)
                                         else value + 1 if isinstance(value, int)
                                         else value + "-x")

    with pytest.raises(ValueError, match=name):
        freeze_calc.decode_section(fingerprints)


@pytest.mark.parametrize("field", [*FIELDS, "policy"])
def test_deliberate_takes_must_equal_fresh_look(field):
    fingerprints = _fingerprints()
    for model in ("base", "h448"):
        value = fingerprints["deliberate_takes"][model][field]
        fingerprints["deliberate_takes"][model][field] = (
            not value if isinstance(value, bool)
            else value + 1 if isinstance(value, int) else value + "-x")

    with pytest.raises(ValueError, match="deliberate_takes"):
        freeze_calc.decode_section(fingerprints)


def test_the_model_field_is_ignored_because_it_differs_by_design():
    fingerprints = copy.deepcopy(_fingerprints())
    fingerprints["qdat"]["h448"]["model"] = "somewhere/else"

    assert freeze_calc.decode_section(fingerprints)["qdat"]["mode"] == "muraja-app-checks-v2"


def test_a_missing_set_is_refused_naming_it():
    fingerprints = _fingerprints()
    del fingerprints["qdat"]

    with pytest.raises(ValueError, match="qdat"):
        freeze_calc.decode_section(fingerprints)


def test_the_committed_baselines_report_equal_fingerprints_for_fresh_look_and_qdat():
    import gzip

    report = json.loads((REPO / "tools/tadabur/nonpro_eval/report.json").read_text())
    dial = {model: json.loads(gzip.decompress(
        (REPO / f"tools/tadabur/confidence_dial/{model}/manifest.json.gz").read_bytes()))
        for model in ("base", "h448")}
    fingerprints = {
        "fresh_look": {model: dial[model]["producer"]["fingerprints"]["checks"]
                       for model in dial},
        "qdat": {model: report["models"][f"qdat/{model}"]["fingerprints"]["checks"]
                 for model in dial},
    }
    fingerprints["deliberate_takes"] = fingerprints["fresh_look"]

    section = freeze_calc.decode_section(fingerprints)

    assert section["fresh_look"] == section["qdat"] == section["deliberate_takes"]
    assert section["qdat"]["mode"] == "muraja-app-checks-v2"
